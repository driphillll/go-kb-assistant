# Go 项目知识库助手

一个基于 RAG 的问答系统：把 Go 项目的源码、README、文档切分入库，然后用自然语言提问，得到带引用溯源的答案。

## 为什么选这个题目

- **领域护城河**：你精通 Go，能设计出真正懂 Go 的切分规则（按 package / 函数 / 方法切，而不是盲目按字符数切），这是纯 AI 背景的人做不出来的。
- **覆盖高频考点**：RAG 全链路（解析 → 切分 → Embedding → 向量库 → 检索 → 重排序 → 引用）几乎出现在每一条 Agent 岗 JD 里。
- **可演进成 Agent**：知识库助手是 L3，后期接入工具调用（读文件、跑 go doc、查符号定义）就升级成 L2+L4 的 Agent，一个项目贯穿 12 周。

## 12 周演进路线

| 阶段 | 周数 | 本项目要做到什么 |
|------|------|------------------|
| 一 | W1–2 | 跑通模型 API + 流式输出（本仓库起点） |
| 二 | W3–5 | 给助手加工具：查符号定义、读文件内容 |
| 三 | W6–8 | 完整 RAG：Go 源码切分 + 向量库 + 重排序 + 引用溯源 + RAGAS 评测 |
| 四 | W9–12 | 多智能体：规划 Agent + 检索 Agent + 审查 Agent；MCP Server；Docker 部署 |

## 快速开始

学习阶段默认用本机 Ollama（免费）。`.env.example` 已配好，模型名按本机实际安装的填（`qwen3:4b` / `qwen3:8b`）。

**通用（Linux / macOS）：**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python step1_hello_llm.py
```

**Windows（本机已验证，注意 `python` 被商店别名劫持，用 `py` 启动器）：**
```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
copy .env.example .env
.venv\Scripts\python.exe step1_hello_llm.py
```
> 在 PyCharm 里：Settings → Project → Python Interpreter → Add Interpreter → 选择本目录 `.venv\Scripts\python.exe` 即可。PyCharm 本身不创造隔离，它只是选用这个 venv。

想切换到 DeepSeek 时，把 `.env` 里的三行按 `.env.example` 中「方案 B」注释替换即可，代码不用改——这就是 OpenAI 兼容接口的好处。

> 提示：qwen3 是思考模型，回答前会先内部推理，等待几秒属正常。课程后期做工具调用时，`qwen3:8b` 的 `tools` 能力更稳，可优先用它。

## 当前进度

- [x] Step 1：模型 API 调用 + 流式输出（`step1_hello_llm.py`）
- [x] Step 2：工具调用 + 最小可运行 Agent（`step2_tool_agent.py`）
  - 三件套：工具（`get_go_doc` / `list_symbols`）+ 规划（工具调用循环）+ 记忆（`messages` 历史）
  - 内置 Go 符号文档作为数据源，Step 3 将替换为真正的 RAG 检索
  - 含 Prompt 对比实验（`prompt_experiment`，弱提示 vs 强提示的工具调用率）
- [x] Step 3：RAG 检索基础版（`rag_core.py` + `step3_rag_agent.py`）
  - `corpus/go_kb.md`：7 个主题的结构化 Go 知识语料（含 Step2 字典里没有的 context / GMP，证明语义检索强于硬编码查表）
  - `rag_core.py`：切分（按标题）→ embedding（Ollama nomic-embed-text）→ JSON 索引 → 余弦相似度检索，指纹变化才重建
  - `step3_rag_agent.py`：**复用 Step2 主循环一字未改，只把 `get_go_doc` 内部从字典查表换成语义检索**；答案强制带来源
  - 端到端实测：模型自主规划 2 轮检索（同步机制 + 两者区别），答案基于片段并标注来源
  - 前置：`ollama pull nomic-embed-text`；`EMBED_MODEL` / `STEP3_MODEL` 可用环境变量覆盖
  - 待进阶：真实 Go 源码切分（按 package/函数）、ChromaDB/FAISS 向量库、rerank 重排序、RAGAS 评测（阶段三起按下方演进表推进）
- [ ] Step 4：多智能体 + 部署

## 阶段三 · RAG 地基与代码硬化（2026-12-23 起）

### 文件分工

| 文件 | 职责 |
|------|------|
| `corpus/go_kb.md` | 知识源：v2 已扩到 55 块（补入 GC / 三色标记 / 逃逸分析 / 泛型 / pprof / 反射等语料）。**只放真实知识**，绝不写负例进去 |
| `rag_core.py` | 检索侧：切分 → embedding → JSON 索引 → 余弦 + BM25 混合检索；已做 6 处代码硬化，注释里标 `【硬化点 N】` |
| `rag_eval.py` | 成绩单：固定评测集 + 命中率/拒答率，每改一处就重跑一次，数字记进下方演进表 |
| `rag_index.json` | 持久化索引：55 块 + 指纹 + 模型名 + `{chunk_id: 向量}` + `bm25` 词法统计（`build_bm25_ranklib` 落盘） |

### 评测集与判定口径

- `GOLDEN`（28 条正例，v2 口径）：覆盖语料现有小节，每题的 `expect` 填期望小节名，命中 = 小节名出现在返回结果里。
- `OUT_OF_SCOPE`（6 条负例，v2 整组换新）：Python GIL、Rust 借用检查、K8s Operator、TCP 慢启动、MySQL MVCC、React Hooks——`go_kb.md` 里没有的主题，期望 `rag_search` 返回 `REFUSAL_MARK` 拒答文案。
- **区分标准只有一条**：答案在不在 `corpus/go_kb.md` 里，不看问题像不像 Go、也不看难不难。v2 补语料后，原 6 条负例主题（三色标记法 / GC 触发 / 逃逸分析 / 泛型 / pprof / 反射）全部入股并迁进 `GOLDEN`，负例整组换新；因此 v2 及以后的分数与 v1 基线（77% / 0%）不是同一套题，对照时须注明「评测集升 v2」。
- 复现命令：`.venv\Scripts\python.exe rag_eval.py`（最后一行输出 `===== 综合：命中率 ... | 拒答率 ... =====`）

### 演进表（前后参照）

| 版本 | 语料 / 索引 | 检索策略 | 正例命中率 | 负例拒答率 | 变化说明 |
|------|------------|----------|-----------|-----------|----------|
| v1 基线 | 21 块，nomic-embed-text:v1.5 | 余弦 + 绝对阈值 0.60，top_k=3 | **77% (17/22)** | **0% (0/6)** | 首套固定评测集；6 条负例 top1 全在 0.642–0.730 越过 0.60，同时 5 条正例的正确小节排 6–9 名被 top3 截断 → 绝对阈值两头失效 |
| v1.1 代码硬化 | 21 块（按 id 绑定重建） | 不变 | **77% (17/22)** | **0% (0/6)** | 等价重构，数字与 v1 完全一致 → 证明硬化没改变检索结果，后续提升才可信 |
| v2 补语料 | 55 块，nomic-embed-text:v1.5 | 余弦 + 绝对阈值 0.60，top_k=3 | **71% (20/28)** | **17% (1/6)** | 评测集升 v2（28 正例 + 6 条换新负例）；语料 21→55 块后 6 条 v1 老题被挤出 top3，0.60 绝对阈值仍挡不住库外 |
| v3-a BM25 混合加权（2026-12-30） | 同 v2 | 余弦 + BM25 加权融合（`COSINE_WEIGHT=0.5`，BM25 缩放到余弦量纲），阈值 0.60 未动 | **86% (24/28)** | **67% (4/6)** | 相对 v2：命中率 +15 个百分点、拒答率 +50 个百分点；6 条 v1 老题 MISS 救回 2 条，v2 新增 6 条 GC 题全命中；库外关键词在词表里 df=0 拉低融合分触发拒答 |
| v3-b 关键词门控 + 相对阈值（待做） | 同 v2 | 关键词门控 + top1-topN gap 替代 0.60 | 待测 | 待测 | 治剩余 2 条库外 LEAK（Rust 借用检查 / TCP 慢启动）与 1 条被 0.60 误杀的「饥饿模式」正例 |

### 代码硬化前后参照（对应 `rag_core.py` 注释）

| 硬化点 | 硬化前 | 硬化后 | 注释标记 |
|--------|--------|--------|----------|
| 1 死码核查 | 清单疑 L151-154 为孤立死码 | 核对后实为解释 `embed([question])` 必须包列表的防坑注释，保留 | `【硬化点 1】` |
| 2 显式 id 绑定 | `chunks` / `vectors` 两个平行列表靠 `zip` 按下标配对，增删/重排会静默错配 | `vectors` 改 `{chunk_id: 向量}` 字典，检索按 `chunk["id"]` 取值；兼容旧列表索引 | `【硬化点 2a/2b】` |
| 3 fingerprint 加 model | 只哈希 `id + text`，换 `EMBED_MODEL` 不触发重建，静默用旧向量 | 指纹纳入 `EMBED_MODEL`，且复用前核对 `saved["model"]` | `【硬化点 3/3b】` |
| 4 归一化 + 点积对齐 | 手写余弦看不出与向量库的关系 | 注释点明 L2 归一化后 `cosθ ≈ 点积` = FAISS IndexFlatIP；计算路径不变，理解等价即可、不必自研 | `【硬化点 4】` |
| 5 阈值标定留痕 | `0.60` 魔法数字散落在函数体 | 提为常量 `SCORE_THRESHOLD = 0.60`，并在此记录 v1 基线依据 | `【硬化点 5】` |
| 6 混合检索权重可调 | `0.5` 写死在 `rag_search` 融合式里 | 提为模块常量 `COSINE_WEIGHT = 0.5`（`BM25_WEIGHT = 1 − COSINE_WEIGHT`），按 `rag_eval.py` 前后对照调整 | `【硬化点 6】` |

**为什么前后数字必须一致**：代码硬化是等价重构，不是质量优化。硬化前跑 77% / 0%，硬化后仍 77% / 0%，才能说明评测尺子没被改动；之后每加一项优化（补语料、BM25、相对阈值）带来的变化，才敢写进这张演进表当阶段三验收证据。
