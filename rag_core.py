"""
Step 3 - RAG 核心模块（检索侧）

职责：把 corpus/ 下的 Go 知识文档变成"可检索的知识库"，并提供一个
       rag_search(question) 函数，供 step3 的 Agent 工具 get_go_doc 调用。

设计原则（对齐 Step2 的"接口不变"思想）：
  - 本模块只负责"给定问题 -> 返回最相关的原文片段 + 来源"。
  - 至于这些片段怎么被模型用、Agent 循环怎么走，交给 step3_rag_agent.py，
    那部分代码与 Step2 完全一致，不用改。

RAG 全链路的四个环节在这里都能看到：
  1) 解析/切分(load + split)  2) 向量化(embed)  3) 入库(build)  4) 检索(search)

运行：
  .venv\\Scripts\\python.exe rag_core.py            # 建库并跑一个示例检索
  .venv\\Scripts\\python.exe rag_core.py --rebuild  # 强制重建索引
"""
import os
import re
import sys
import json
import math
import hashlib
from collections import Counter
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
CORPUS_DIR = BASE_DIR / "corpus"
INDEX_FILE = BASE_DIR / "rag_index.json"          # 简易持久化：存 chunk + 向量
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# 【硬化点 5｜0.60 阈值标定留痕】
# 硬化前：0.60 直接写在 rag_search 的过滤条件里（魔法数字），没有标定依据。
# 硬化后：提成常量并留痕。v1 基线（21 块、nomic-embed-text:v1.5）：
#   正例命中率 77% (17/22)、负例拒答率 0% (0/6)；
#   库外负例 top1 0.642~0.730 全过 0.60，库内正确小节却低到 0.600~0.671。
#   结论：绝对阈值两头失效，0.60 只是当前基线留痕，后续由关键词门控 + BM25 替代。
SCORE_THRESHOLD = 0.60
# 【硬化点 6｜混合检索权重可调】
# 余弦主语义相近、BM25 主精确词命中；0.5/0.5 为起步值，按 rag_eval.py 前后对照调整。
COSINE_WEIGHT = 0.5

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
)


# ------------------------------------------------------------
# 环节 1：加载 + 切分
# 按 markdown 的二级标题(##)切块，每块带上"来源文件 + 小节标题"元信息。
# 为什么按标题切而不是按字数硬切？因为标题是天然的语义边界——这是你
# 作为 Go 工程师的领域知识能派上用场的地方（真实项目里可按 package/函数切）。
# ------------------------------------------------------------
def load_and_split(corpus_dir=CORPUS_DIR):
    chunks = []
    for md in sorted(Path(corpus_dir).glob("*.md")):
        text = md.read_text(encoding="utf-8")
        # 先按一级标题(#)切成"主题块"，主题名作为归属；再在每个主题块内按
        # 二级标题(##)细分。这样每块都能正确归属到它所属的主题，不会串台。
        topics = re.split(r"(?=^# )", text, flags=re.MULTILINE)
        for topic in topics:
            topic = topic.strip()
            if not topic:
                continue
            h1 = re.match(r"^#\s+(.+)$", topic, flags=re.MULTILINE)
            topic_name = h1.group(1).strip() if h1 else md.stem
            subparts = re.split(r"(?=^## )", topic, flags=re.MULTILINE)
            for part in subparts:
                part = part.strip()
                if not part:
                    continue
                h2 = re.match(r"^##\s+(.+)$", part, flags=re.MULTILINE)
                section = h2.group(1).strip() if h2 else topic_name
                # 正文里补上主题名，避免"缓冲与同步"这种小节名脱离主题后语义不清
                body = part if h1 else f"# {topic_name}\n{part}"
                chunks.append({
                    "id": hashlib.md5(f"{md.name}:{topic_name}:{section}".encode()).hexdigest()[:12],
                    "source": md.name,
                    "topic": topic_name,
                    "section": section,
                    "text": body,
                })
    return chunks


# ------------------------------------------------------------
# 环节 2：向量化
# 用 Ollama 的 OpenAI 兼容 /embeddings 接口。nomic-embed-text 每次调一个文本，
# 这里逐个调用（文本量小，够用；量大时改成批量）。
# ------------------------------------------------------------
def embed(texts):
    vectors = []
    for t in texts:
        resp = client.embeddings.create(model=EMBED_MODEL, input=t)
        vectors.append(resp.data[0].embedding)
    return vectors


# ------------------------------------------------------------
# 环节 3：建索引并持久化
# 计算文档指纹(corpus 内容哈希)，没变化就复用旧索引，避免每次重算。
# ------------------------------------------------------------
def _corpus_fingerprint(chunks):
    # 【硬化点 3｜fingerprint 加 model 校验】
    # 硬化前：只哈希 id + text，换 EMBED_MODEL 时指纹不变，旧模型的向量会被继续复用，
    #         与新模型的问句向量不在同一语义空间，静默算错且无从察觉。
    # 硬化后：把 EMBED_MODEL 一并纳入指纹，换模型必然触发重建。
    joined = "".join(c["id"] + c["text"] for c in chunks)
    return hashlib.md5((EMBED_MODEL + joined).encode("utf-8")).hexdigest()


# ------------------------------------------------------------
# 【环节 3b】BM25 词法索引（v3 混合检索备用；build_index 已调本区块建统计并落盘，
#             rag_search 尚未接入 BM25 融合打分，待写 bm25_score）
#
# 一、BM25 是什么
#   Okapi BM25 是信息检索领域最经典的"词法相关性打分"算法，可以看作 TF-IDF 的改进版。
#   它和向量余弦是互补的两路，正好治当前 0.60 绝对阈值两头失效的病：
#     - 余弦（稠密向量）：把文本压成 768 维向量，擅长"字面不同但语义相近"；
#       缺点是语义空间稠密，库外问题（如 Python GIL）也总能蹭到 0.64~0.73，
#       所以光靠调绝对阈值挡不住库外、还会误杀库内。
#     - BM25（稀疏词项）：只数字面词频、不做语义泛化；库外问题的关键词在词表里
#       df=0 -> BM25 分数全为 0，天然适合做"关键词门控 / 直接拒答"。
#
# 二、打分公式（对查询 Q 里每个出现在文档 D 中的词 t 求和）
#     score(D, Q) = Σ IDF(t) × f(t,D)·(k1+1) / [ f(t,D) + k1·(1 − b + b·|D|/avgdl) ]
#     IDF(t)      = ln( 1 + (N − n(t) + 0.5) / (n(t) + 0.5) )
#
#   N      = 文档总数（本项目当前 55 块）
#   n(t)   = 含词 t 的文档数，即 df（document frequency）
#   f(t,D) = 词 t 在文档 D 中出现的次数，即 tf（term frequency）
#   |D|    = 文档 D 的词数；avgdl = 所有文档的平均词数
#   k1     ≈ 1.2~2.0，控制"词频饱和"：f 增大时分子分母同步增长，分数趋近上界 (k1+1)，
#            即命中 1→5 次加分明显、10→50 次几乎不加分，防止堆词刷分（边际递减）
#   b      ≈ 0.75，控制"长度归一化"：长文档 |D| 大、分母大、分数被压低，
#            需要更多命中才比得过短文档；b=0 表示完全不惩罚文档长度
#
#   三项直觉：IDF 管"这个词稀不稀有"、TF 饱和管"多命中几次值不值钱"、
#             长度归一化管"文档长是不是白占了便宜"。
#
# 三、中文分词这个坑（本项目 corpus/go_kb.md 中文为主，必须处理）
#   英文可以直接 split() 按空格切，中文不行：整段话会被当成 1 个 token，BM25 直接失效。
#   下面的 _tokenize 用零依赖的最小方案：中文取相邻字 bigram（2 字词），
#   英文/数字按 [a-z0-9_]+ 整词切，全部转小写。例如
#     "三色标记法 goroutine" -> ["goroutine", "三色", "色标", "标记", "记法"]
#   想更准可换 jieba 分词，但会多一个依赖；先用 bigram 跑通前后对照再决定。
#
# 四、为什么给两个函数 + 统一口径（2026-12-29 规整）
#   手写版（build_bm25_manual）能看清每一步、零新依赖；库版（build_bm25_ranklib）
#   调 rank_bm25.BM25Okapi 统计词项，并转成与手写版同构的纯 dict。
#   两版共用 _tokenize、同样的 k1/b/epsilon 与同一套 ATIRE IDF 公式
#   （负 IDF 用 epsilon × 平均 IDF 兜底），同一 query 的打分只差浮点误差——
#   这才是"理解等价即可"的可验证实证。
#   两版都只返回可 JSON 序列化的纯 dict，可直接落进 rag_index.json；
#   需要库版 get_scores 做对照时调 load_bm25_okapi() 按需重建对象，不落盘对象。
#   本区块不改动 build_index / rag_search 的任何调用处。
# ------------------------------------------------------------
def _tokenize(text):
    """把文本切成 BM25 用的 token 列表：中文 bigram + 英文/数字整词（零依赖）。

    类比 Go：先把 UTF-8 字符串转小写，再按正则抽出词元；中文没有空格分隔，
    所以额外用滑窗取相邻 2 字词。两版 BM25 必须共用本函数，否则分词口径不同
    就无法做分数对照。
    """
    text = text.lower()
    # ① 英文/数字整词：goroutine、mutex、go1 等按词边界整体抽出
    words = re.findall(r"[a-z0-9_]+", text)
    # ② 连续汉字串滑窗取 bigram；单字成串时保留单字，避免丢信息
    cjk_bigrams = []
    for han in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(han) == 1:
            cjk_bigrams.append(han)
        else:
            cjk_bigrams.extend(han[i:i + 2] for i in range(len(han) - 1))
    return words + cjk_bigrams


def build_bm25_manual(chunks, k1=1.5, b=0.75, epsilon=0.25):
    """【实现一：手写 BM25 词法索引】只建"文档侧词频统计"，不预先算 query-doc 分数。

    参数：
      chunks          : load_and_split() 返回的块列表，每块含 id / text 等字段
      k1, b, epsilon  : BM25 超参，默认 1.5 / 0.75 / 0.25（与 rank_bm25.BM25Okapi 默认一致，便于对照）

    返回 dict（按 chunk_id 显式绑定，与 index["vectors"] 的风格一致）：
      {
        "engine": "manual", "k1": 1.5, "b": 0.75, "epsilon": 0.25,
        "N": 文档总数, "avgdl": 平均词数,
        "doc_len": {chunk_id: 该块 token 总数},
        "tf":      {chunk_id: {词: 出现次数}},
        "df":      {词: 含该词的文档数},
        "idf":     {词: 逆文档频率},
      }

    为什么索引里没有分数：查询 Q 是运行时才输入的，建索引时并不知道 Q，
    所以只能先存 tf / df / 文档长度，等 query 来了再代公式现算每块得分。
    """
    # ① 每块分词：{chunk_id: [token, ...]}，用 id 做键而非列表下标，避免错配
    docs = {c["id"]: _tokenize(c["text"]) for c in chunks}
    N = len(docs)
    doc_len = {cid: len(toks) for cid, toks in docs.items()}
    avgdl = sum(doc_len.values()) / N if N else 0.0

    # ② tf：Counter ≈ Go 的 map[string]int 计数器，统计每块里各词出现几次
    tf = {cid: Counter(toks) for cid, toks in docs.items()}

    # ③ df：逐"块"累加，同一块里某词出现 5 次，df 也只 +1（数的是文档数不是次数）
    df = Counter()
    for freqs in tf.values():
        for term in freqs:          # 遍历 dict 的键 = 该块出现过的不同词
            df[term] += 1

    # ④ IDF：与 rank_bm25.BM25Okapi 完全对齐（ATIRE 变体）
    #   公式 ln((N − n + 0.5)/(n + 0.5))，注意不含外层 +1。
    #   此前手写版写成 ln(1 + (N−n+0.5)/(n+0.5))（Robertson-Sparck Jones 变体），
    #   虽 top3 排序一致，但分数最大差 0.84，不能作为"两版等价"的实证。
    #   当某词出现在超过一半文档时 IDF 为负，库版用 epsilon × 平均 IDF 兜底，
    #   这里照搬同一规则，保证两版分数只剩浮点误差。
    #    直觉：词越罕见（n(t) 越小），(N−n+0.5)/(n+0.5) 越大，权重越高。
    raw_idf = {
        term: math.log((N - n + 0.5) / (n + 0.5))
        for term, n in df.items()
    }
    average_idf = sum(raw_idf.values()) / len(raw_idf) if raw_idf else 0.0
    eps = epsilon * average_idf
    idf = {term: (val if val >= 0 else eps) for term, val in raw_idf.items()}
    return {
        "engine": "manual", "k1": k1, "b": b, "epsilon": epsilon,
        "N": N, "avgdl": avgdl,
        "doc_len": doc_len, "tf": tf, "df": dict(df), "idf": idf,
    }


def build_bm25_ranklib(chunks, k1=1.5, b=0.75, epsilon=0.25):
    r"""【实现二：调用 rank_bm25 库】用 BM25Okapi 统计词法索引，输出可落盘纯 dict。

    前置：.venv 需安装 rank_bm25：
      .venv\Scripts\python.exe -m pip install rank_bm25 -i https://pypi.tuna.tsinghua.edu.cn/simple
    仍用"函数内延迟 import"：没装库也不影响 rag_core.py 导入和余弦检索。

    为什么不把 BM25Okapi 对象直接塞进索引（2026-12-29 规整）：
      对象不能 JSON 序列化，build_index 里 json.dumps(index) 会直接 TypeError，
      导致索引无法落盘。现在本函数用库算出 df / idf / doc_len 等统计后，
      转成与 build_bm25_manual 完全同构的纯 dict，可直接写进 rag_index.json；
      后续 bm25_score(question, index["bm25"]) 一套逻辑就能同时服务两版。
      需要库版 get_scores 做等价对照时，调 load_bm25_okapi() 按需重建对象。
    """
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise ImportError(
            "未安装 rank_bm25；如需使用库版 BM25，请先执行："
            r".venv\Scripts\python.exe -m pip install rank_bm25 "
            r"-i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from exc

    corpus = [_tokenize(c["text"]) for c in chunks]
    order = [c["id"] for c in chunks]                      # 显式保存"下标 -> chunk_id"映射
    bm25 = BM25Okapi(corpus, k1=k1, b=b, epsilon=epsilon)  # k1 控词频饱和，b 控长度归一化
    doc_len = {cid: len(toks) for cid, toks in zip(order, corpus)}
    tf = {cid: Counter(toks) for cid, toks in zip(order, corpus)}
    df = Counter()
    for freqs in tf.values():
        for term in freqs:
            df[term] += 1
    return {
        "engine": "rank_bm25", "k1": k1, "b": b, "epsilon": epsilon,
        "N": bm25.corpus_size, "avgdl": bm25.avgdl,
        "doc_len": doc_len, "tf": tf, "df": dict(df),
        "idf": dict(bm25.idf),   # 直接取库版 IDF（含 epsilon 兜底），与手写版同口径
    }


def load_bm25_okapi(chunks, k1=1.5, b=0.75, epsilon=0.25):
    """按需重建 BM25Okapi 对象，仅用于与 bm25_score 做打分对照，不落盘对象。

    返回 (bm25, order)：bm25.get_scores(_tokenize(question)) 的第 i 项
    对应 order[i]（chunk_id），仍靠显式映射而非 zip 猜顺序。
    """
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise ImportError(
            "未安装 rank_bm25；如需使用库版 BM25，请先执行："
            r".venv\Scripts\python.exe -m pip install rank_bm25 "
            r"-i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from exc

    corpus = [_tokenize(c["text"]) for c in chunks]
    order = [c["id"] for c in chunks]
    return BM25Okapi(corpus, k1=k1, b=b, epsilon=epsilon), order

def bm25_score(question, bm25_index):
    """按已落盘的 bm25 统计现算每块词法分数，与 BM25Okapi.get_scores 同口径。

    返回 {chunk_id: score}（全库，不排序、不截断）；词表外词 idf=0 自动忽略。
    """

    # Step 1｜查询分词，口径必须与建索引一致
    q_tokens = _tokenize(question)

    # Step 2｜从 bm25_index 取超参和统计，不重新推 IDF
    k1, b = bm25_index["k1"], bm25_index["b"]  # 1.5 / 0.75
    avgdl = bm25_index["avgdl"] or 1.0  # 70.6，防除零
    idf = bm25_index["idf"]  # 2362 词项，ATIRE 口径 + epsilon 兜底

    # Step 3｜预筛查询词表内 token，并记录门控信号
    terms = [(t, idf[t]) for t in q_tokens if t in idf]  # 不去重，对齐库版

    # Step 4｜逐块代入公式累加（长度归一化项每块只算一次）
    #
    # 公式即 Σ IDF(t) × f(t,D)·(k1+1) / [f(t,D) + k1·(1−b+b·|D|/avgdl)]。
    # 返回值建议是全库 55 项的 {chunk_id: 分数}，
    # 不要在里面排序或截断——排序、top_k、融合都交给 rag_search，
    # 这样同一份分数还能拿去跑诊断和前后对照。用 cid 显式绑定，延续项目里 vectors 的 id 绑定风格，不用 zip 猜顺序。
    scores = {}
    for cid, freqs in bm25_index["tf"].items():
        dl = bm25_index["doc_len"][cid]
        norm = k1 * (1 - b + b * dl / avgdl)
        s = 0.0
        for t, w in terms:
            f = freqs.get(t, 0)
            if f:
                s += w * (f * (k1 + 1)) / (f + norm)
        scores[cid] = s
    return scores


def build_index(force=False):
    chunks = load_and_split()
    fp = _corpus_fingerprint(chunks)

    if INDEX_FILE.exists() and not force:
        saved = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        # 【硬化点 3b｜双保险】除指纹外再显式核对索引里的 model 字段
        if saved.get("fingerprint") == fp and saved.get("model") == EMBED_MODEL:
            print(f"[索引] 复用现有索引（{len(saved['chunks'])} 个块），指纹与模型一致。")
            return saved
        print(f"[索引] 指纹或模型已变化（旧 model={saved.get('model')}，当前 {EMBED_MODEL}），准备重建。")

    print(f"[索引] 开始构建：{len(chunks)} 个块，embedding 模型={EMBED_MODEL} ...")
    vecs = embed([c["text"] for c in chunks])
    # 【硬化点 2a｜显式 id 绑定】
    # 硬化前：vectors 是与 chunks 等长的平行列表，检索靠 zip 按下标配对（隐含契约），
    #         任一侧增删/重排都会静默错配且不报错。
    # 硬化后：vectors 改成 {chunk_id: 向量} 字典，向量与块通过 id 显式绑定。
    vec_by_id = {c["id"]: v for c, v in zip(chunks, vecs)}
    index = {
        "fingerprint": fp,
        "model": EMBED_MODEL,
        "chunks": chunks,
        "vectors": vec_by_id,
        "bm25": build_bm25_ranklib(chunks),
    }
    INDEX_FILE.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"[索引] 已写入 {INDEX_FILE.name}")
    return index


# ------------------------------------------------------------
# 环节 4：检索
# 余弦相似度排序，取 top-k。返回带来源的片段文本。
# 注意：这就是 Step2 里 get_go_doc 要返回的"文档"——只不过现在不是字典
# 精确匹配，而是语义相似度匹配，所以问法变了也能命中。
# ------------------------------------------------------------
def _cosine(a, b):
    # 【硬化点 4｜归一化 + 点积对齐 IndexFlatIP】
    # 硬化前：手写余弦 = 点积 / (|a|*|b|)，只当独立公式看，不清楚与向量库的关系。
    # 硬化后：点明等价关系，计算路径不变——nomic-embed-text 输出已 L2 归一化（|a|≈|b|≈1），
    #         故 cosθ ≈ a·b；FAISS IndexFlatIP 做的正是「归一化向量 + 内积」，
    #         手写 zip+余弦与 IndexFlat 等价。按总纲贯穿原则：理解等价即可，不必自研/引入 FAISS。
    # 余弦相似度：衡量两个向量"方向是否一致"，取值 [-1, 1]。
    # 关键直觉：只比方向、不比长度——两段文字若语义相同，即使向量模长不同，
    # 夹角也接近 0，cos 接近 1；所以比欧氏距离更适合做文本相关性打分。
    # 公式：cosθ = (a·b) / (|a| × |b|)
    #   分子点积：方向越一致越大；分母把两个向量长度归一化掉，只剩夹角信息。
    # 类比 C++：a、b 都是 768 维 float 数组，这里就是手写的一趟点积 + 两趟平方和。
    # ① 点积 a·b：对应维度相乘再求和。又见 zip——按位置配对两个等长向量。
    dot = sum(x * y for x, y in zip(a, b))
    # ② |a|、|b| 模长：各维度平方和开根号（**0.5 等价于 math.sqrt，省一次 import）。
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    # ③ 相除得 cosθ。+1e-10 是防除零：若某向量全是 0（na 或 nb 为 0），
    #    直接除会 ZeroDivisionError；加极小量兜底，对正常结果几乎无影响。
    #    nomic-embed-text 输出已 L2 归一化（模长≈1），理论上分母≈1，但保留这行更稳。
    return dot / (na * nb + 1e-10)


def rag_search(question, top_k=3, index=None):
    # ① index=None 是默认参数：不传时为 None，`or` 右侧的 build_index() 会执行；
    #    传了现成索引（如主程序已 build 好的 idx）就直接复用，避免每次重复建库。
    index = index or build_index()

    # ② embed() 收"文本列表"、返回"向量列表"，[0] 取出第一个（这里只有一个）向量。
    #    关键：问题必须和文档块用同一个模型编码，两者才落在同一语义空间、可比 cosine。
    #    为什么必须包 [question]：embed 内部是 for t in texts，若直接传字符串，
    #    Python 会逐字符遍历，把问题拆成单字去向量化，[0] 只拿到第一个字的向量（隐性坑）。
    #    列表包一层 = 让"建库传 N 条"和"检索传 1 条"复用同一个 embed 函数。
    # 【硬化点 1｜死码核查结论】
    # 硬化前清单疑 L151-154 是"孤立死码"；核对后实为解释 embed([question])
    # 为什么必须包列表的防坑注释（直接传字符串会被逐字符遍历），有教学价值，保留不改。
    qvec = embed([question])[0]

    # 【硬化点 2b｜显式 id 绑定，兼容旧索引】
    # 硬化前：for chunk, vec in zip(index["chunks"], index["vectors"]) 按位置配对，
    #         隐含"两列表长度相同且顺序一致"的契约，zip 还会按短列表静默截短。
    # 硬化后：统一转成 id -> 向量映射，再按 chunk["id"] 显式取值；
    #         旧的平行列表索引仍能读（向后兼容），新索引已是 dict 结构。
    chunks = index["chunks"]
    raw_vecs = index["vectors"]
    assert len(chunks) == len(raw_vecs), "chunks 与 vectors 数量不一致，索引可能损坏"
    if isinstance(raw_vecs, dict):
        vec_by_id = raw_vecs
    else:
        vec_by_id = {c["id"]: v for c, v in zip(chunks, raw_vecs)}

    # # ③ scored 的元素形如 (相似度分数, chunk字典)，例如 (0.82, {"source": ..., ...})。
    # scored = []
    # for chunk in chunks:
    #     scored.append((_cosine(qvec, vec_by_id[chunk["id"]]), chunk))
    # # ⑤ key=lambda x: x[0] 表示"拿元组的第 0 项（分数）当排序键"；
    # #    reverse=True 表示从高到低。排完序 scored[0] 就是最相关的块，下面的 top_k 切片才有意义。
    # scored.sort(key=lambda x: x[0], reverse=True)
    #
    # ## 原来的———— # 无条件取前 3，不管相似度多低
    # # hits = scored[:top_k]
    # # 【硬化点 5｜使用标定常量】
    # hits = [(s, c) for s, c in scored[:top_k] if s >= SCORE_THRESHOLD]  # 低相似的丢弃

    # ③ 全库两路分数，按 chunk_id 对齐（都不在这里排序/截断）
    cos_by_id = {
        chunk["id"]: _cosine(qvec, vec_by_id[chunk["id"]])
        for chunk in chunks
    }
    bm25_by_id = (
        bm25_score(question, index["bm25"])
        if index.get("bm25") else {c["id"]: 0.0 for c in chunks}
    )

    # ④ 把 BM25 缩放到余弦量纲，余弦原值不动，保证 0.60 阈值本轮大体可比
    bm25_max = max(bm25_by_id.values()) or 1.0
    cos_max = max(cos_by_id.values()) or 1.0
    BM25_WEIGHT = 1.0 - COSINE_WEIGHT
    final = {
        cid: COSINE_WEIGHT * cos_by_id[cid] + BM25_WEIGHT * (bm25_by_id[cid] / bm25_max) * cos_max
        for cid in cos_by_id
    }

    # ⑤ 统一排序、统一截 top_k（原来 427/432 的结构不变，只换分数源）
    scored = [(final[chunk["id"]], chunk) for chunk in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = [(s, c) for s, c in scored[:top_k] if s >= SCORE_THRESHOLD]
    print(f"      [RAG检索] top-{top_k} 命中：" +
          ", ".join(f"{c['source']}#{c['section']}({s:.3f})" for s, c in hits))
    if not hits:
        return "知识库中没有与该问题相关的内容。请不要编造，如实告知用户。"
    else:
        # 拼成一段"参考资料"，并附带来源，供模型引用
        body = "\n\n".join(
            f"---\n来源：{c['source']} → {c['section']}\n{c['text']}" for _, c in hits
        )
        return body


if __name__ == "__main__":
    force = "--rebuild" in sys.argv
    idx = build_index(force=force)
    # 取第一个非 -- 开头的参数作为问题，允许 "rag_core.py --rebuild 问题" 这种顺序
    positional = [a for a in sys.argv[1:] if not a.startswith("--")]
    demo = positional[0] if positional else "channel 是怎么做同步的？"
    print("\n[示例检索] 问题：", demo)
    print("\n[返回给模型的参考资料]\n")
    print(rag_search(demo, top_k=5, index=idx))
