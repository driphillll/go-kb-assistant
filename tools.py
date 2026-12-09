from rag_core import rag_search, build_index

_INDEX_CACHE = None

def get_go_doc(query: str, top_k: int = 3) -> str:
    """按语义检索 Go 知识库，返回最相关的原文片段（含来源）。"""
    global _INDEX_CACHE
    # 2026/12/9 workbuddy修改非致命但值得顺手改的4——build_index 每次重建开销大，缓存到模块级，首次调用构建一次即可
    if _INDEX_CACHE is None:
        _INDEX_CACHE = build_index()
    print(f"      [工具执行] get_go_doc(query={query!r}, top_k={top_k})")
    return rag_search(query, top_k=top_k, index=_INDEX_CACHE)


def list_symbols() -> str:
    """列出知识库里可查询的主题。"""
    print("      [工具执行] list_symbols()")
    from rag_core import load_and_split
    names = sorted({c["section"] for c in load_and_split()})
    return "可查询主题：" + ", ".join(names)


TOOL_IMPL = {
    "get_go_doc": get_go_doc,
    "list_symbols": list_symbols,
}

TOOLS_CALL_SCHEMA = [
   {
        "type": "function",
        "function": {
            "name": "get_go_doc",
            "description": "用自然语言检索 Go 知识库，返回最相关的原文片段和来源。回答 Go 相关问题时优先调用。支持概念性问题，如'channel 如何做同步'、'GMP 是什么'。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要检索的问题或主题描述"},
                    "top_k": {
                        "type": "integer",
                        "description": "返回最相关的几条片段，默认 3；问题宽泛可调到 5",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_symbols",
            "description": "列出知识库里所有可查询的 Go 主题。不确定有哪些内容可查时调用。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]