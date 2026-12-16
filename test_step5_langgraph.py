from unittest import TestCase

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.constants import END
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from langfuse import get_client   # 2026/12/16 修复：原误写 from langgraph_sdk import get_client，那返回的是 LangGraphClient（连 Server 用），没有 flush()；要 flush trace 的是 LangFuse 的 client

from step5_langgraph import run_agent

class Test(TestCase):
    def test_run_agent(self):
        sys_customized = """你在玩"数字炸弹"猜数字游戏。
- 目标数字在 0~100 之间。
- 每轮只调用 digital_boom(num) 工具传入你猜的数字。
- 工具返回"数字太小"就往大猜，"数字太大"就往小猜，用二分法逼近。
- 直到返回"答对了"结束。
现在直接调用工具猜第一个数（建议从 50 开始），不要向用户提问。"""
        # msg, error = run_agent("gin 这个仓库有多少 star？", sys_customized)
        msg, error = run_agent("现在玩数字炸弹游戏，看看你几次能猜中数字", sys_customized, thinking=True)
        get_client().flush()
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