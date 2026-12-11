from unittest import TestCase

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.constants import END
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode

from step5_langgraph import run_agent


class Test(TestCase):
    def test_run_agent(self):
        msg, error = run_agent("gin 这个仓库有多少 star？")
        if error is not None:
            self.fail()
        else:
            print(f"{msg}")
        # run_agent("context关闭后如何告知他启动的context?", """是一位资深的 Go 后端工程师，拥有一个 Go 知识库可以检索。
        # run_agent("在中国，工作了16年能享受几天年假？", """是一位资深的 Go 后端工程师，拥有一个 Go 知识库可以检索。
# 回答问题时必须遵守：
# 无论回答问题有无关系，都必须先调用 get_go_doc 工具检索相关资料，基于工具返回的原文片段作答，不要凭记忆编造。
# 若工具返回"没有相关内容"，就如实告知用户知识库未收录该问题，不要编造答案。""")



def boom() -> str:
    """故意抛异常的工具。"""
    raise ValueError("BOOM-test")


def run_tool(tool, handle_errors: bool):
    """构造最小图，手动喂一条工具调用消息，返回执行后的 messages。"""
    g = StateGraph(MessagesState)
    g.add_node("tools", ToolNode([tool], handle_tool_errors=handle_errors))
    g.set_entry_point("tools")
    g.add_edge("tools", END)
    call = {"name": tool.__name__, "args": {}, "id": "call_1", "type": "tool_call"}
    return g.compile().invoke({
        "messages": [AIMessage(content="", tool_calls=[call])]
    })["messages"]


class TestToolError(TestCase):
    def test_default_raises(self):
        """默认配置：异常原样抛出，没有回填。"""
        with self.assertRaisesRegex(ValueError, "BOOM-test"):
            run_tool(boom, handle_errors=False)

    def test_explicit_backfill(self):
        """显式开启：异常被回填成 status='error' 的 ToolMessage。"""
        msgs = run_tool(boom, handle_errors=True)
        errs = [m for m in msgs if isinstance(m, ToolMessage)]
        self.assertEqual(len(errs), 1)
        self.assertEqual(errs[0].status, "error")
        self.assertIn("BOOM-test", errs[0].content)