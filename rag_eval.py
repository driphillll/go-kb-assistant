"""
rag_eval.py —— RAG 检索评测脚本

用途：把"我感觉检索准了"变成"命中率 78%，加了 BM25 后 91%"——
      这是模块一阶段三验收、模块二 W5 Evals 报告、以及 FDE 面试最吃的量化证据。

用法：
  1. 在下方 GOLDEN 里填金标准问题（目标 20~30 条，已放 8 条种子）
  2. 运行：.venv\\Scripts\\python.exe rag_eval.py
  3. 每次改 rag_core.py（阈值/分块/加 BM25/重排），重跑一次，把数字记进表格

依赖：rag_core.py 的 build_index() / rag_search()
"""
from rag_core import build_index, rag_search

# 金标准数据集：每条 = 一个真实问题 + 期望命中的"小节名"
# - q      ：用户真会怎么问。别照抄标题，要写成口语化问法，才测得出语义检索。
# - expect ：期望召回内容里出现的关键字，填 corpus/go_kb.md 的 ## 小节名最稳，
#            因为 rag_search 返回里有"来源：文件 → 小节名"这一行，一定包含它。
GOLDEN = [
    {"q": "goroutine 一开始占多少内存？",     "expect": "调度与开销"},
    {"q": "无缓冲 channel 为什么能当同步点？", "expect": "缓冲与同步"},
    {"q": "Mutex 等待久了会怎样？",           "expect": "饥饿模式"},
    {"q": "Go 里接口不用显式声明实现吗？",     "expect": "隐式实现"},
    {"q": "多个 defer 谁先执行？",            "expect": "执行顺序"},
    {"q": "怎么让请求超时后自动取消？",        "expect": "超时控制"},
    {"q": "GOMAXPROCS 控制的是什么？",         "expect": "三者关系"},
    {"q": "某个 P 空闲了会从别处拿任务吗？",   "expect": "work stealing"},
    # —— 补齐剩下的 6 个小节 ——
    {"q": "开了上万个 goroutine 就能更快吗？", "expect": "适用场景"},
    {"q": "从已关闭的 channel 接收会怎样？", "expect": "常见操作"},
    {"q": "为什么建议用 defer mu.Unlock()？", "expect": "基本用法"},
    {"q": "空接口 interface{} 底层存了什么？", "expect": "底层结构"},
    {"q": "recover 一定要放在 defer 里吗？", "expect": "与 recover 配合"},
    {"q": "父 context 取消后子 goroutine 怎么退出？", "expect": "取消传播"},
    # —— 已有 8 个小节各再补 1 条口语化问法 ——
    {"q": "goroutine 切换为什么不涉及系统调用？", "expect": "调度与开销"},
    {"q": "有缓冲 channel 什么时候不会阻塞？", "expect": "缓冲与同步"},
    {"q": "饥饿模式下锁按什么顺序交给等待者？", "expect": "饥饿模式"},
    {"q": "接口的定义方和实现方为什么要解耦？", "expect": "隐式实现"},
    {"q": "defer 的参数是何时求值的？", "expect": "执行顺序"},
    {"q": "WithTimeout 和 WithDeadline 用来干什么？", "expect": "超时控制"},
    {"q": "M 为什么要绑定 P 才能执行 G？", "expect": "三者关系"},
    {"q": "某个 P 的本地队列空了怎么办？", "expect": "work stealing"},
]

OUT_OF_SCOPE = [
    {"q": "三色标记法是什么？", "note": "库内无 GC 内容"},
    {"q": "Go 的 GC 什么时候触发？", "note": "库内无 GC 内容"},
    {"q": "Go 的逃逸分析是怎么做的？", "note": "库内无编译器内容"},
    {"q": "Go 泛型怎么用类型约束？", "note": "库内无泛型内容"},
    {"q": "pprof 怎么定位 CPU 热点？", "note": "库内无性能剖析内容"},
    {"q": "Go 的反射是怎么实现的？", "note": "库内无 reflect 内容"},
]

# rag_core.py 第 172 行拒答时返回的固定文案，做成常量，避免两处字符串写岔
REFUSAL_MARK = "知识库中没有与该问题相关的内容"

def evaluate(index=None, top_k=3):
    """
    跑一遍 GOLDEN，统计命中率，并打印没命中的 bad case。

    参数：
      index  : 传入已建好的索引可复用；不传则自己 build_index()
      top_k  : 每次检索取前几块，和 rag_search 的参数保持一致

    返回：
      (hit, total, rate) —— 命中数、总数、命中率（0~1 的浮点数）
    """
    index = index or build_index()  # 同一个 or 惯用法：有现成索引就不重建

    hit = 0       # 命中计数器
    misses = []   # 收集没命中的 case，最后统一打印

    for case in GOLDEN:
        q, expect = case["q"], case["expect"]
        result = rag_search(q, top_k=top_k, index=index)
        ok = expect in result
        if ok:
            hit += 1
        else:
            misses.append((q, expect, result))

    total = len(GOLDEN)  # ← 从这里开始全部是 4 空格缩进，在循环外
    rate = hit / total if total else 0.0

    refused = 0
    leaks = []
    for neg_case in OUT_OF_SCOPE:
        nq = neg_case["q"]
        nresult = rag_search(nq, top_k=top_k, index=index)
        if REFUSAL_MARK in nresult:
            refused += 1
        else:
            leaks.append((nq, nresult))

    neg_total = len(OUT_OF_SCOPE)
    refusal_rate = refused / neg_total if neg_total else 0.0

    print(f"\n===== 正例命中率：{hit}/{total} = {rate:.0%} =====")
    for q, expect, result in misses:
        print(f"[MISS] {q}")
        print(f"       期望包含「{expect}」，实际返回：{result[:120]}...")

    print(f"\n===== 负例拒答率：{refused}/{neg_total} = {refusal_rate:.0%} =====")
    for nq, nresult in leaks:
        print(f"[LEAK] {nq}（本该拒答却返回了内容）")
        print(f"       实际返回：{nresult[:120]}...")

    print(f"\n===== 综合：命中率 {rate:.0%} | 拒答率 {refusal_rate:.0%} =====")
    return hit, total, rate, refused, neg_total, refusal_rate


if __name__ == "__main__":
    idx = build_index()
    evaluate(index=idx)  # 这是基线数字；以后每改一次 rag_core.py 就重跑一次并记录
