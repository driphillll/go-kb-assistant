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
import hashlib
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
    index = {"fingerprint": fp, "model": EMBED_MODEL, "chunks": chunks, "vectors": vec_by_id}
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

    # ③ scored 的元素形如 (相似度分数, chunk字典)，例如 (0.82, {"source": ..., ...})。
    scored = []
    for chunk in chunks:
        scored.append((_cosine(qvec, vec_by_id[chunk["id"]]), chunk))
    # ⑤ key=lambda x: x[0] 表示"拿元组的第 0 项（分数）当排序键"；
    #    reverse=True 表示从高到低。排完序 scored[0] 就是最相关的块，下面的 top_k 切片才有意义。
    scored.sort(key=lambda x: x[0], reverse=True)

    ## 原来的———— # 无条件取前 3，不管相似度多低
    # hits = scored[:top_k]
    # 【硬化点 5｜使用标定常量】
    hits = [(s, c) for s, c in scored[:top_k] if s >= SCORE_THRESHOLD]  # 低相似的丢弃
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
