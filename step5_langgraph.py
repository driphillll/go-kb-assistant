import json
import os
import sys
import uuid

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import START, END
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from openai import OpenAI

from langgraph_tiny_demo_v3 import print_messages
from tools import TOOLS_CALL_SCHEMA, TOOL_IMPL

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=os.getenv("OPENAI_URL", "http://localhost:11434/v1"),
)
STEP5_MODEL = os.getenv("STEP5_MODEL", "qwen3:8b")

SYSTEM_PROMPT = """你是一位资深的 Go 后端工程师，拥有一个 Go 知识库可以检索。
回答问题时必须遵守：
1. 先调用 get_go_doc 工具检索相关资料，基于工具返回的原文片段作答，不要凭记忆编造。
2. 如果不确定知识库里有哪些主题，先调用 list_symbols。
3. 问题宽泛时可把 get_go_doc 的 top_k 调到 5，收集齐资料再综合回答。
4. 最终答案用中文简洁回答，并在结尾用一行标注信息来源（格式：来源：文件名 → 小节标题）。只引用工具实际返回的片段来源。"""


# ===== 把 BaseMessage 列表转回你熟悉的 OpenAI dict 格式 =====
# 真实项目里，这个返回值就是 client.chat.completions.create(messages=...) 的实参
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}

def to_openai_messages(messages: list):
    """把 state 里的 BaseMessage 列表转成 OpenAI SDK 能吃的 dict 列表。

    注意方向：state 里存的是 LangChain 风格（name/args），
    但 create() 要的是 OpenAI 风格（function.name/function.arguments），
    所以这里必须做一次反向翻译，不能把 m.tool_calls 原样塞进去。
    """
    out = []
    for m in messages:
        d = {"role": ROLE_MAP.get(m.type, m.type), "content": m.content}
        if getattr(m, "tool_calls", None):
            # tc 是 m.tool_calls 里的每一项（一条工具调用），形如：
            # {"name": "get_go_doc", "args": {...}, "id": "call_1", "type": "tool_call"}
            # 列表推导式：逐个取 tc，拼成 OpenAI 要的字典，收集进 d["tool_calls"]
            d["tool_calls"] = [{
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    # LangChain 参数是 dict，SDK 要求 JSON 字符串，故 dumps 转回去
                    "arguments": json.dumps(tc["args"], ensure_ascii=False),
                }
            } for tc in m.tool_calls]
        if isinstance(m, ToolMessage):
            # 工具结果必须带 tool_call_id，模型才知道这条结果对应哪次调用
            d["tool_call_id"] = m.tool_call_id
        out.append(d)
    return out

CALL_N = 0

## 定义Node节点
def plan(state: MessagesState) -> dict:
    global CALL_N
    CALL_N += 1
    print(f"\n  [PLAN 第 {CALL_N} 次进入]")

    ## plan 主要是调用llm
    response = client.chat.completions.create(
        model=STEP5_MODEL,
        messages=to_openai_messages(state["messages"]),
        tools=TOOLS_CALL_SCHEMA,
        tool_choice="auto",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    msg = response.choices[0].message if response.choices else None
    if msg is None:
       raise RuntimeError(
           f"模型调用失败：choices 为空，model={STEP5_MODEL}, "
           f"finish_reason={getattr(response, 'finish_reason', None)}"
       )

    # ---- 把模型的返回转成 LangChain 消息，存进 state ----
    # 1) content 可能是 None（模型只发工具调用、不说话），AIMessage 要字符串，故 or "" 兜底
    content = msg.content or ""

    # 2) 方向：SDK 返回的是 OpenAI 风格（call.function.name / .arguments string），
    #    但 state 里必须存 LangChain 风格（name / args dict / id / type="tool_call"），
    #    因为下游的 tools_condition 和 ToolNode 只认这个格式。
    lc_calls = []
    for call in (msg.tool_calls or []):          # 模型本轮没要调工具时，空列表即可
        # SDK 的 arguments 是 JSON 字符串，如 '{"query":"channel 同步","top_k":3}'
        # ToolNode 执行工具时要的是 dict，所以这里 json.loads 解析成字典
        args = call.function.arguments or "{}"   # 字段路径：call.function.arguments
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:         # 模型偶尔吐非法 JSON，兜底成空 dict 别让它炸
                args = {}
        lc_calls.append({
            "name": call.function.name,          # 注意是 call.function.name，不是 call.name
            "args": args,                        # dict，不是 JSON 字符串
            "id": call.id,                       # 回填 ToolMessage 时靠它对齐是哪次调用
            "type": "tool_call",                 # 单数，写 "tool_calls" 会导致解析失败
        })

    # 3) 用关键字参数构造 AIMessage：
    #    不能写 AIMessage(assistant_msg)——第一个位置参数是 content，塞 dict 会 ValidationError
    return {"messages": [AIMessage(content=content, tool_calls=lc_calls)]}


def build_graph():
    build = StateGraph(MessagesState)
    build.add_node("plan", plan)
    build.add_node("tools", ToolNode(list(TOOL_IMPL.values())))
    build.add_edge(START, "plan")
    build.add_conditional_edges("plan", tools_condition, {"tools": "tools", END: END})
    build.add_edge("tools", "plan")
    return build

def run_agent(question: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    app = build_graph().compile(
        checkpointer=MemorySaver(),
        interrupt_before=["tools"],
    )
    config = {"configurable": {"thread_id": f"step5-{uuid.uuid4()}"}}

    initial = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question),
    ]
    print_messages("初始message(invoke传入）", initial)

    plan_count: int = 0
    print(f"\n=== 第{(plan_count:= plan_count + 1)}次 invoke ===")
    ##  初始化系统参数->plan->route->tools
    snap = app.invoke({"messages": initial}, config)

    while app.get_state(config).next:
        next_nodes = app.get_state(config).next
        print(f"暂停点：{next_nodes}")
        choice = input("确认执行工具？[y=执行 / n=拒绝 / q=退出，默认 y]: ").strip().lower() or "y"
        if choice == "q":
            print("用户退出。")
            return
        if choice == "n":
            print("用户拒绝执行工具。")
            return ""
        print("用户决定:", choice)

        print(f"\n=== 第{(plan_count := plan_count + 1)}次 invoke(None, config) ===")
        app.invoke(None, config)

    print_messages("最终 messages", snap["messages"])
    return snap["messages"][-1].content

if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "三色标记法如何保证GC的稳定和一致性？"

    run_agent(question)