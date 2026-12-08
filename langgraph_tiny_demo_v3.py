"""
LangGraph 最小示例 v3 —— messages 全程由 MessagesState 接管

对照你以前手写的 messages = [{"role": "system", ...}, ...]：
  以前：自己 append、自己管顺序、自己把整个 list 传给 create()
  现在：MessagesState 就是带 messages 字段的 TypedDict，节点只返回「新消息」，
        add_messages reducer 自动追加到 state（同 id 覆盖旧消息）。

本 demo 演示四件事：
  1. SYSTEM_PROMPT / USER_PROMPT 作为 SystemMessage / HumanMessage 在 invoke 时传入
  2. plan 节点把 state["messages"] 转成 OpenAI 格式喂给模型（这里用假模型，接口一致）
  3. 模型返回的 AIMessage(tool_calls) 由 add_messages 自动追加
  4. ToolNode 执行工具后自动回填 ToolMessage，再回 plan 拿最终答案

运行（先确保 langgraph 已装进 .venv）：
  .venv\\Scripts\\python.exe langgraph_tiny_demo_v3.py
"""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

SYSTEM_PROMPT = "你是 Go 后端专家。先调用 get_go_doc 检索，再基于原文回答。"


# ===== 工具：和 v2 一样，普通函数 + docstring 就是工具 schema =====
def get_go_doc(query: str, top_k: int = 3) -> str:
    """按语义检索 Go 知识库，返回最相关的原文片段（含来源）。"""
    print(f"      [工具执行] get_go_doc(query={query!r}, top_k={top_k})")
    return "（示例）channel 用于 goroutine 之间同步... 来源：go-concurrency.md → channel"


# ===== 把 BaseMessage 列表转回你熟悉的 OpenAI dict 格式 =====
# 真实项目里，这个返回值就是 client.chat.completions.create(messages=...) 的实参
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant", "tool": "tool"}


def to_openai_messages(msgs: list) -> list[dict]:
    out = []
    for m in msgs:
        d = {"role": ROLE_MAP.get(m.type, m.type), "content": m.content}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = m.tool_calls
        if isinstance(m, ToolMessage):
            d["tool_call_id"] = m.tool_call_id
        out.append(d)
    return out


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


# ===== PLAN 节点：喂模型 + 收模型返回 =====
# 用全局计数只是为了打印「第几次进 plan」，判断逻辑本身不依赖它
CALL_N = 0


def plan(state: MessagesState) -> dict:
    global CALL_N
    CALL_N += 1
    print(f"\n  [PLAN 第 {CALL_N} 次进入]")

    # 真实项目：把下面这个列表传给 create(messages=..., tools=TOOLS, tool_choice="auto")
    print("  喂给模型的 messages（由 state['messages'] 转来）：")
    for d in to_openai_messages(state["messages"]):
        print("   ", d)

    # 假模型：看 state 里有没有 ToolMessage 来判断是第几轮，不依赖 Ollama
    # 真实项目把这一段换成 response = create(...)，然后取 response.choices[0].message
    if any(isinstance(m, ToolMessage) for m in state["messages"]):
        print("  [假模型] 已看到工具结果 → 返回最终答案（无 tool_calls）")
        return {"messages": [
            AIMessage(content="根据知识库：channel 用于 goroutine 之间同步...（来源：go-concurrency.md → channel）")
        ]}

    print("  [假模型] 还没工具结果 → 返回带 tool_calls 的 AIMessage")
    return {"messages": [AIMessage(
        content="",
        tool_calls=[{
            "name": "get_go_doc",
            "args": {"query": "channel 同步", "top_k": 3},
            "id": "call_1",
            "type": "tool_call",
        }],
    )]}


def build_graph():
    b = StateGraph(MessagesState)
    b.add_node("plan", plan)
    b.add_node("tools", ToolNode([get_go_doc]))       # 自动执行 + 自动回填 ToolMessage
    b.add_edge(START, "plan")
    b.add_conditional_edges("plan", tools_condition, {"tools": "tools", END: END})
    b.add_edge("tools", "plan")                        # 回边：tools 跑完再问模型
    return b


def main():
    app = build_graph().compile(
        checkpointer=MemorySaver(),
        interrupt_before=["tools"],                    # 进 tools 前停 = step4 的 CONFIRM
    )
    config = {"configurable": {"thread_id": "demo-v3"}}

    # 关键：SYSTEM_PROMPT + USER_PROMPT 作为初始消息传进来
    # （v2 里 SYSTEM_PROMPT 是模块级常量、不进 state；这里改为进 state，可追溯可追踪）
    initial = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content="channel 是怎么同步的？"),
    ]
    print_messages("初始 messages（invoke 传入）", initial)

    print("\n=== 第一次 invoke ===")
    snap = app.invoke({"messages": initial}, config)
    print_messages("暂停时的 messages", snap["messages"])
    print("暂停点 next:", app.get_state(config).next)

    choice = input("确认执行工具？[y=执行 / q=退出，默认 y]: ").strip().lower() or "y"
    if choice == "q":
        print("用户退出。")
        return
    print("用户决定:", choice)

    print("\n=== 第二次 invoke(None, config) ===")
    result = app.invoke(None, config)
    print_messages("最终 messages", result["messages"])
    print("暂停点 next（空=图已跑完）:", app.get_state(config).next)


if __name__ == "__main__":
    main()
