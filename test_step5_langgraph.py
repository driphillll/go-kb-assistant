from unittest import TestCase

from step5_langgraph import run_agent


class Test(TestCase):
    def test_run_agent(self):
        # run_agent("context关闭后如何告知他启动的context?", """是一位资深的 Go 后端工程师，拥有一个 Go 知识库可以检索。
        run_agent("在中国，工作了16年能享受几天年假？", """是一位资深的 Go 后端工程师，拥有一个 Go 知识库可以检索。
回答问题时必须遵守：
无论回答问题有无关系，都必须先调用 get_go_doc 工具检索相关资料，基于工具返回的原文片段作答，不要凭记忆编造。
若工具返回"没有相关内容"，就如实告知用户知识库未收录该问题，不要编造答案。""")
        self.fail()
