import json
import random
import re

import httpx

from rag_core import rag_search, build_index

_INDEX_CACHE = None

API, TIMEOUT, MAX_CHARS = "https://api.github.com", 8.0, 2000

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

def get_repo_info(owner: str, repo: str) -> str:
    """查询github上某个开源仓库的公开信息（只读）。

    当用户问某 Go 项目的 star 数、简介、最近更新、开源协议、issue 数或仓库地址时用。
    只发一个 GET 请求；不写文件、不建目录，响应在内存里解析成结构化文本。
    """
    ## 入口路径先做白名单校验，防止"../.."这些
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", owner) or \
        not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", repo):
        return "参数不合法：owner/repo 只能含字母、数字、下划线、点、连字符。"

    headers = {"Accept": "application/vnd.github+json",
               "User-Agent": "go-kb-assistant/learning"}

    try:
        # with 上下文管理器：进块建连接池，出块自动关闭（类似 Go 的 defer resp.Body.Close()，
        # 或 C++ RAII 的局部对象析构），不用手动关，异常时也保证释放。
        with httpx.Client(headers=headers, timeout=TIMEOUT) as c:
            r = c.get(f"{API}/repos/{owner}/{repo}")   # 发一个 GET，r 是含状态码/响应头的响应对象

        # 先把 404 单独挑出来给用户一句人话——仓库不存在是"正常的结果"，不是故障。
        if r.status_code == 404:
            return f"未找到仓库 {owner}/{repo}（404）。"

        # raise_for_status()：检查 HTTP 状态码，2xx（200/201...）静默放过，
        # 4xx/5xx（除已单独处理的 404 外）抛 HTTPStatusError 异常，落到下面 except。
        # 注意：它不返回值、也不"修复"响应，纯粹是个"状态码不对就炸"的断言。
        # 类比 Go：等价 if r.StatusCode >= 400 { return err }，省得你每次手动判。
        # 关键：不加这句的话，500 错误也会带着错误体往下走 r.json()，
        #       可能解析出一堆垃圾却当成正常结果喂给模型。
        r.raise_for_status()

        # r.json()：把响应体里的 JSON 文本解析成 Python dict（类似 Go 的 json.Unmarshal）。
        # 响应体不是合法 JSON 时抛 ValueError（JSONDecodeError 是它的子类），下面统一接住。
        d = r.json()
    except httpx.TimeoutException:
        # 超时：连接或读取超过 TIMEOUT 秒，网络慢/被墙时会走这里。
        return f"查询超时（{TIMEOUT}s），未取得结果。"
    except httpx.HTTPStatusError as e:
        # 上面 raise_for_status() 抛出的异常，e.response.status_code 能拿到具体错误码（如 403 限流）。
        return f"Github 返回错误 {e.response.status_code}，未取得结果。"
    except (httpx.RequestError, ValueError):
        # RequestError：DNS 失败、连接被拒等底层网络错；ValueError：r.json() 解析失败。
        # 两者都是"拿不到结果"，不必细究，统一回一句否定信号给模型即可。
        return "网络或JSON解析失败，未取得结果。"

    info = {
        "仓库": d.get("full_name"),
        "语言": d.get("language"),
        "简介": d.get("description"),
        "Star": d.get("stargazers_count"),
        "Fork": d.get("forks_count"),
        "未关闭 issue": d.get("open_issues_count"),
        "协议": (d.get("license") or {}).get("spdx_id"),
        "最近更新": d.get("pushed_at"),
        "地址": d.get("html_url"),
    }
    text = json.dumps(info, ensure_ascii=False, indent=2)
    return text[:MAX_CHARS] + "\n...(已截断)" if len(text) > MAX_CHARS else text

###############################  test crash excepion tool ###########################

# 模块加载时设置随机种子（全局固定，程序运行期间不再改变）
SEED = 42          # 想复现就固定这个值；想每次不同可改成 None
random.seed(SEED)
# 全局目标数字，整个程序运行期间保持不变
random_boom: int = random.randint(0, 100)

def digital_boom(num: int = 50) -> str:
    """数字炸弹（猜数字游戏）
    用户随机传入一个0~100的数字，如果没传默认传入50
    当用户传入一个数字过大，会抛出数字过大的异常；当用户传入一个数字过小，会抛出数字过小的异常。
    当用户传入的数字和实际数字一致，则返回正确
    """
    if num < random_boom:
        raise ValueError("数字太小，请调大参数")
    elif num > random_boom:
        raise ValueError("数字太大，请调小参数")
    else:
        return "答对了"

#####################################################################################

###############################  declare tools  #####################################

TOOL_IMPL = {
    "get_go_doc": get_go_doc,
    "list_symbols": list_symbols,
    "get_repo_info": get_repo_info,
    "digital_boom": digital_boom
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
    {
        "type": "function",
        "function": {
            "name": "get_repo_info",
            "description": "查询github上某个开源仓库的公开信息（只读）。当用户问某 Go 项目的 star 数、简介、最近更新、开源协议、issue 数或仓库地址时用。只发一个 GET 请求；不写文件、不建目录，响应在内存里解析成结构化文本。",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string", "description": "Github owner"},
                    "repo": {"type": "string", "description": "Github repo"},
                },
                "required": ["owner", "repo"],
            },
        }
    },
    {
        "type": "function",
        "function": {
            "name": "digital_boom",
            "description": "测试异常用",
            "parameters": {
                "type": "object",
                "properties": {
                    "num": {"type": "integer", "description": "传入的数字炸弹的数字"},
                }
            }
        }
    },
]