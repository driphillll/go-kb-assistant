"""
LangGraph 最小示例 —— 用最短代码看懂「状态机 + 人工确认中断点」
对照 step4 的 CONFIRM 节点理解。

运行（先确保 langgraph 已装进 .venv）：
  .venv\\Scripts\\python.exe langgraph_tiny_demo.py
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver


# ① State = 图上流动的数据，相当于 step4 里的 messages 列表
#    进阶写法是 Annotated[list, operator.add]（自动追加），这里手动拼接更直观
class State(TypedDict):
    messages: list


# ② Node = 干活的函数。输入 State，返回要更新的字段
def plan(state: State) -> dict:
    """PLAN：模拟模型规划要不要调工具。真实场景这里放 create()"""
    print("  [PLAN] 模型决定：调用工具 get_go_doc()")
    return {"messages": state["messages"] + ["模型想调 get_go_doc()"]}


def tools(state: State) -> dict:
    """TOOLS：真正执行工具并回填 = step4 的 EXECUTE + OBSERVE"""
    print("  [TOOLS] 执行工具，回填结果")
    return {"messages": state["messages"] + ["工具结果：channel 用于同步..."]}


# ③ 条件边 = 决定 PLAN 之后走哪条路，相当于 step4 第 219 行 if not raw_calls
def route(state: State) -> str:
    last = state["messages"][-1]
    return "tools" if "想调" in last else END


def build_graph():
    """搭图四步：建 State → 加节点 → 连边 → compile"""
    b = StateGraph(State)
    b.add_node("plan", plan)
    b.add_node("tools", tools)
    b.add_edge(START, "plan")
    b.add_conditional_edges("plan", route, {"tools": "tools", END: END})
    return b


def demo_1_no_interrupt():
    """demo 1：普通图，无中断 —— 就是一次函数调用"""
    print("\n=== demo 1：无中断 ===")
    app = build_graph().compile()
    result = app.invoke({"messages": ["用户问题：channel 怎么同步？"]})
    print("结果:", result["messages"])


def demo_2_interrupt():
    """demo 2：带中断 —— 对应 step4 的 CONFIRM"""
    print("\n=== demo 2：interrupt_before=['tools'] ===")
    app = build_graph().compile(
        checkpointer=MemorySaver(),   # 存状态，暂停后靠 thread_id 找回
        interrupt_before=["tools"],   # 进 tools 节点前停
    )
    config = {"configurable": {"thread_id": "demo-1"}}

    # 第一次 invoke：跑到 tools 前停住
    print("\n--- 第一次 invoke ---")
    print("state:", app.invoke({"messages": ["用户问题：channel 怎么同步？"]}, config)["messages"])

    # 看停在哪：next 显示 ('tools',) 表示下一步要进 tools 但被拦住了
    print("暂停点 next:", app.get_state(config).next)

    # 人工确认：step4 的 confirm_tool_calls() 那套逻辑放这里
    choice = input("确认执行工具？[y=执行 / q=退出，默认 y]: ").strip().lower() or "y"
    if choice == "q":
        print("用户退出。")
        return
    print("用户决定: 执行")

    # 第二次 invoke：传 None，靠 thread_id 找回状态，从暂停处恢复
    print("\n--- 第二次 invoke(None, config) ---")
    print("结果:", app.invoke(None, config)["messages"])


if __name__ == "__main__":
    # demo_1_no_interrupt()
    demo_2_interrupt()
