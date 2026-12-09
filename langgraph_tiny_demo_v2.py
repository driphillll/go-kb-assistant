"""
LangGraph 最小示例 v2 —— 自动版：用 MessagesState + ToolNode 接管消息处理
对照 v1（langgraph_tiny_demo.py）看，哪些代码消失了、哪些还得自己写。

运行（先确保 langgraph 已装进 .venv）：
  .venv\\Scripts\\python.exe langgraph_tiny_demo_v2.py

与 v1 的三点变化：
  1. State 改成 MessagesState —— messages 自动追加，不用手动 state["messages"] + [...]
  2. tools 节点改成 ToolNode —— 工具自动执行 + 自动回填 tool 消息
  3. 条件边改成 tools_condition —— 自动判断有没有 tool_calls

没变的（永远是你的）：system prompt、TOOLS schema、模型调用、confirm 的 y/n/e

说明：plan 节点用假模型（写死返回 tool_calls），这样不依赖 Ollama 也能随时跑通。
      真实项目里把 plan 换成 step4 的 create() 调用即可，消息处理方式完全一样。
"""

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver


# ===== 照搬 step4 的静态定义：工具实现、Schema、Prompt =====
def get_go_doc(query: str, top_k: int = 3) -> str:
    """按语义检索 Go 知识库，返回最相关的原文片段（含来源）。"""
    return f"（示例）检索 {query!r}，top_k={top_k} 的结果..."


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_go_doc",
            "description": "用自然语言检索 Go 知识库。回答 Go 问题时优先调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要检索的问题"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 3", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
]
SYSTEM_PROMPT = "你是 Go 后端专家。先调用 get_go_doc 检索，再基于原文回答。"


# ===== 规划节点：真实项目里这里放 create()；假模型版写死一个工具调用 =====
def plan(state: MessagesState) -> dict:
    print("  [PLAN] 假模型决定：调用 get_go_doc(query='channel 同步', top_k=3)")
    # v1 里这里要手动拼 state["messages"] + [assistant_msg]；
    # v2 只返回新消息，add_messages reducer 自动追加到 state
    out = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_go_doc", "arguments": '{"query":"channel 同步","top_k":3}'},
        }],
    }
    return {"messages": [out]}


def build_graph():
    b = StateGraph(MessagesState)
    b.add_node("plan", plan)
    b.add_node("tools", ToolNode([get_go_doc]))       # 自动执行 + 回填 tool 消息
    b.add_edge(START, "plan")
    b.add_conditional_edges("plan", tools_condition, {"tools": "tools", END: END})  # 自动判断
    b.add_edge("tools", "plan")
    return b


def main():
    app = build_graph().compile(
        checkpointer=MemorySaver(),
        interrupt_before=["tools"],   # 停在 ToolNode 之前 = step4 的 CONFIRM
    )
    config = {"configurable": {"thread_id": "demo-v2"}}
    question = "channel 是怎么同步的？"

    print("=== 第一次 invoke ===")
    snap = app.invoke({"messages": [{"role": "user", "content": question}]}, config)
    print("暂停点 next:", app.get_state(config).next)
    print("消息条数:", len(snap["messages"]))

    # 人工确认 —— 这段永远是你的，框架只负责停
    choice = input("确认执行工具？[y=执行 / n=拒绝 / q=退出，默认 y]: ").strip().lower() or "y"
    if choice == "q":
        print("用户退出。")
        return
    print("用户决定:", choice)

    print("\n=== 第二次 invoke(None, config) ===")
    result = app.invoke(None, config)
    print("消息流转:")
    for m in result["messages"]:
        print("  ", type(m).__name__, "|", getattr(m, "content", None))


if __name__ == "__main__":
    main()
