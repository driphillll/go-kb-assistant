import os
import sys

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import START, END
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from openai import OpenAI

from langgraph_tiny_demo_v3 import print_messages
from tools import TOOLS_CALL_SCHEMA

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

CALL_N = 0

# ===== 把 BaseMessage 列表转回你熟悉的 OpenAI dict 格式 =====
# 真实项目里，这个返回值就是 client.chat.completions.create(messages=...) 的实参
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}

def to_openai_messages(messages: list):
    out = []
    for m in messages:
        d = {"role": ROLE_MAP.get(m.type, m.type), "content": m.content}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = m.tool_calls
        if isinstance(m, ToolMessage):
            d["tool_call_id"] = m.tool_call_id
        out.append(d)
    return out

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
       return {
           ## 有问题，应该怎么处理？
           "messages": []
       }

    assistant_msg = {
        "role": "assistant",
        "content": msg.content,
    }
    if msg.tool_calls:
        raw_calls = []
        for call in msg.tool_calls:
            raw_calls.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments or "{}"
                    }
                }
            )
        assistant_msg["tool_calls"] = raw_calls
    return {"messages": [AIMessage(assistant_msg)]}


def build_graph():
    build = StateGraph(MessagesState)
    build.add_node("plan", plan)
    build.add_node("tools", ToolNode([TOOLS_CALL_SCHEMA]))
    build.add_edge(START, "plan")
    build.add_conditional_edges("plan", tools_condition, {"tools": "tools", END: END})
    build.add_edge("tools", "plan")
    return build

def run_agent(question: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    app = build_graph().compile(
        checkpointer=MemorySaver(),
        interrupt_before=["tools"],
    )
    config = {"configurable": {"thread_id": "step5"}}

    initial = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question),
    ]
    print_messages("初始message(invoke传入）", initial)

    print("\n=== 第一次 invoke ===")
    ##  初始化系统参数->plan->route->tools
    app.invoke({"messages": initial}, config)

    choice = input("确认执行工具？[y=执行 / q=退出，默认 y]: ").strip().lower() or "y"
    if choice == "q":
        print("用户退出。")
        return
    print_messages("用户决定:", choice)

    print("\n=== 第二次 invoke(None, config) ===")
    app.invoke(None, config)


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "三色标记法如何保证GC的稳定和一致性？"

    run_agent(question)