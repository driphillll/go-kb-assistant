import json
import os
import sys
import uuid

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import START, END
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langfuse.openai import OpenAI
from langfuse import observe, get_client

from tools import TOOLS_CALL_SCHEMA, TOOL_IMPL

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=os.getenv("OPENAI_URL", "http://localhost:11434/v1"),
)
STEP5_MODEL = os.getenv("STEP5_MODEL", "qwen3:8b")

SYSTEM_PROMPT = """你是一位 Go 后端工程师，有一个 Go 知识库可以检索。规则：
1. 问题涉及知识库覆盖的主题（Go、并发、channel、context、调度等）时，先调用 get_go_doc 检索，基于返回片段作答。
2. 工具返回"没有相关内容"时，如实说知识库未收录，不要编造，也不要标来源。
3. 闲聊、通用常识、知识库不覆盖的话题可直接回答，但不要标注来源。
4. 只有实际用了工具返回才标来源（来源：文件名 → 小节）。绝不虚构来源。
5. 问某个具体开源仓库的 star、协议、更新时间等"项目基本信息"时调 get_repo_info；问 Go 语言概念/原理时调 get_go_doc。"""


# ===== 把 BaseMessage 列表转回你熟悉的 OpenAI dict 格式 =====
# 真实项目里，这个返回值就是 client.chat.completions.create(messages=...) 的实参
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}

# 2026/12/9 workbuddy修改非致命但值得顺手改的6——原从 langgraph_tiny_demo_v3 教学 demo 导入 print_messages，正式脚本不该依赖 demo，改为本文件内联
def print_messages(title: str, msgs: list) -> None:
    print(f"\n--- {title}（共 {len(msgs)} 条）---")
    for i, m in enumerate(msgs):
        role = ROLE_MAP.get(m.type, m.type)
        extra = ""
        if getattr(m, "tool_calls", None):
            extra = f"  tool_calls={m.tool_calls}"
        if isinstance(m, ToolMessage):
            extra = f"  tool_call_id={m.tool_call_id}"
        print(f"  [{i}] {role:9s} | {m.content!r}{extra}")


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

## 定义Node节点
def plan(state: MessagesState, config: RunnableConfig) -> dict:
    # 2026/12/9 workbuddy修改非致命但值得顺手改的5——CALL_N 用模块级全局，多次 run_agent 会累加且并发不安全；改为按 state 里已有 AIMessage 条数推断本轮次数，无额外状态
    plan_no = sum(1 for m in state["messages"] if isinstance(m, AIMessage)) + 1
    print(f"\n  [PLAN 第 {plan_no} 次进入]")

    # 2026/12/16 新增——thinking 由 run_agent 经 config['configurable'] 传入，默认 False（与旧行为一致）；
    # LangGraph 会自动把 invoke 的 config 注入节点第二个参数，无需改 build_graph、无需闭包工厂
    enable_thinking = config.get("configurable", {}).get("thinking", False)

    ## plan 主要是调用llm
    response = client.chat.completions.create(
        model=STEP5_MODEL,
        messages=to_openai_messages(state["messages"]),
        tools=TOOLS_CALL_SCHEMA,
        tool_choice="auto",
        extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
    )
    msg = response.choices[0].message if response.choices else None
    if msg is None:
        # 2026/12/9 workbuddy修改非致命但值得顺手改的1——finish_reason 在 choices[0] 上而非 response 顶层，从顶层取恒为 None，报错信息会误导排查
        raise RuntimeError(
           f"模型调用失败：choices 为空，model={STEP5_MODEL}, "
           f"finish_reason={getattr(response.choices[0], 'finish_reason', None) if response.choices else None}"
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
    #    不能写 AIMessage(assistant_msg)——第一个位置参数
    #    是 content，塞 dict 会 ValidationError
    return {"messages": [AIMessage(content=content, tool_calls=lc_calls)]}


# 2026/12/9 workbuddy修改非致命但值得顺手改的4——build_graph 每次调用都重建节点/边，图结构其实是固定的，缓存 builder 复用（compile 仍每次生成新 app，互不干扰）
_GRAPH_BUILDER = None

def build_graph():
    global _GRAPH_BUILDER
    if _GRAPH_BUILDER is not None:
        return _GRAPH_BUILDER
    build = StateGraph(MessagesState)
    build.add_node("plan", plan)
    # 2026/12/16 修复——handle_tool_errors 必须是 True：字符串会把每条错误替换成固定话术，
    # 丢掉 raise 里的"数字太小/太大"真实信息，模型只能瞎猜(实测 50,75,62,37,87...)。
    # 想带真实信息就是用 True(回填 Error: ValueError('数字太小，请调大参数'))，或传 callable 自己拼。
    build.add_node("tools", ToolNode(list(TOOL_IMPL.values()), handle_tool_errors=True))
    build.add_edge(START, "plan")
    build.add_conditional_edges("plan", tools_condition, {"tools": "tools", END: END})
    build.add_edge("tools", "plan")
    _GRAPH_BUILDER = build
    return build

# 2026/12/9 workbuddy修改非致命但值得顺手改的3——thread_id 每次 uuid4 随机导致 MemorySaver 的 checkpoint 无法复用、不能续聊；改为可选参数，传入则复用同一会话，不传仍按原行为随机
@observe(name="step5_agent_run")
def run_agent(question: str, system_prompt: str = SYSTEM_PROMPT, thread_id: str | None = None, thinking: bool = False) -> str:
    app = build_graph().compile(
        checkpointer=MemorySaver(),
        interrupt_before=["tools"],
    )
    # 2026/12/16 新增——把 thinking 开关塞进 config，plan 节点从 config 读取（默认 False，向后兼容）
    config = {"configurable": {"thread_id": thread_id or f"step5-{uuid.uuid4()}", "thinking": thinking}}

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
        cur = app.get_state(config)  # 一次取出，避免重复调用
        next_nodes = cur.next
        # 暂停时的最后一条 AIMessage 带 tool_calls，里面有模型真正要调的工具名
        target = next((m for m in reversed(cur.values.get("messages", []))
                       if isinstance(m, AIMessage) and m.tool_calls), None)
        tool_names = [tc["name"] for tc in target.tool_calls] if target else []
        print(f"暂停点：{next_nodes}（待执行工具：{', '.join(tool_names)}）")

        # 2026/12/9 workbuddy修改非致命但值得顺手改的7——step4 的确认支持 e（编辑工具参数），step5 迁移时漏了；这里补上：暂停在 tools 前时读 state 的最后一条 AIMessage，按 id 覆盖其 tool_calls 的 args，再恢复执行（add_messages 按 id 替换不追加，已实测）
        choice = input("确认执行工具？[y=执行 / n=拒绝 / e=编辑参数 / q=退出，默认 y]: ").strip().lower() or "y"
        if choice == "q":
            # 2026/12/9 workbuddy修改非致命但值得顺手改的2——函数签名声明 -> str，q 分支裸 return 会返回 None，与类型不符；改为返回空串保持一致
            print("用户退出。")
            return "", "用户退出"
        if choice == "n":
            print("用户拒绝执行工具。")
            return "", "用户拒绝执行工具。"
        if choice == "e":
            cur = app.get_state(config)
            msgs = list(cur.values.get("messages", []))
            target = next((m for m in reversed(msgs)
                           if isinstance(m, AIMessage) and m.tool_calls), None)
            if target is None:
                print("当前没有可编辑的工具调用。")
                continue
            print("当前待执行的工具调用：")
            for i, tc in enumerate(target.tool_calls):
                print(f"  [{i}] {tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})")
            sel = input(f"编辑第几个（0~{len(target.tool_calls) - 1}，默认 0）: ").strip() or "0"
            try:
                idx = int(sel)
                tc = target.tool_calls[idx]
            except (ValueError, IndexError):
                print("序号无效，已取消编辑。")
                continue
            raw = input(f"输入新参数 JSON（原: {json.dumps(tc['args'], ensure_ascii=False)}）: ").strip()
            try:
                new_args = json.loads(raw) if raw else tc["args"]
            except json.JSONDecodeError as ex:
                print(f"参数不是合法 JSON，已取消编辑：{ex}")
                continue
            new_calls = [dict(t) for t in target.tool_calls]
            new_calls[idx] = {**tc, "args": new_args}
            app.update_state(config, {"messages": [
                AIMessage(content=target.content, id=target.id, tool_calls=new_calls)
            ]})
            print("参数已更新，继续执行。")
        print("用户决定:", choice)

        print(f"\n=== 第{(plan_count := plan_count + 1)}次 invoke(None, config) ===")
        snap = app.invoke(None, config)

    print_messages("最终 messages", snap["messages"])
    return snap["messages"][-1].content, None

if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "三色标记法如何保证GC的稳定和一致性？"

    run_agent(question)
    get_client().flush()
