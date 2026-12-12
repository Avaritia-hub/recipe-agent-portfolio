# 方太智能食谱 Agent（Recipe Agent Portfolio v1.1.2）

[![CI - Tests and Offline NLU/RAG Benchmark](https://github.com/Avaritia-hub/recipe-agent-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/Avaritia-hub/recipe-agent-portfolio/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-009688?logo=fastapi&logoColor=white)
![RAGFlow](https://img.shields.io/badge/RAGFlow-Multi--Slot%20RRF-6E56CF)
![Tests](https://img.shields.io/badge/Pytest-49%20Passed-2EA043)

> **一个面向真实家庭多人共餐场景的「确定性安全主链路 + 多槽位 RRF 检索 + 异步防幻觉解释」AI Agent 系统。**  
> 基于 2,000 道本地真实菜谱（1,574 道可推荐）与逐原料可溯源营养账本，解决传统大模型推荐食谱中**过敏漏检、多人条件混淆、多轮换菜丢失约束、营养数值编造、检索命中率低与高并发阻塞**六大工程痛点。项目源自浙江省大学生人工智能竞赛“方太”专项赛团队作品，经多轮架构重构与量化压测演进为完整工程作品集。

---

## 一、最新实机界面演示（左右分栏协同工作台）

### 1. 自然语言规划与逐道知识增强说明（左对话 + 右菜单协同面板）
> 输入 `我对虾过敏，推荐三道粤菜晚餐`，首份安全菜单 1 秒左右直出，右侧实时展示菜品卡片、食材与烹饪时间，后台 RAGFlow 说明通过 JSON 契约与安全校验后自动逐道回填（耗时 6.7 秒，零幻觉）。

![左右分栏初规划与逐道说明](docs/screenshots/01-workbench-plan.png)

### 2. 多轮局部换菜（锁定保留 + 精准替换 + 过敏约束继承）
> 同一会话追问 `把第二道换掉`，系统自动锁定保留第 1、3 道（`蒸鹅蛋`、`蒸木耳素饺子`），仅替换第 2 道为 `金针菇蒸粉丝` 并保持虾过敏硬约束通过，右侧实时标注「已保留 / 本轮替换」与新菜说明（耗时 3.4 秒）。

![多轮局部换菜与保留替换状态](docs/screenshots/02-multiturn-replace.png)

### 3. 逐人营养估算、钠预算核验与原料级证据追溯
> 严格遵守**「不编造未知数值」**原则：逐项展示热量、蛋白质、脂肪、碳水、钠预算（每餐 600 mg 规划目标）、营养数据覆盖率、缺失项说明以及每道菜的生料投料质量与成分来源证据。

![逐人营养估算与硬约束复检](docs/screenshots/03-nutrition-and-constraints.png)

---

## 二、核心量化战绩（全部基于独立基准与真机实测）

详细评估口径、分场景拆解与一键复跑命令见 [**架构演进与量化基准战报 (PORTFOLIO_BENCHMARK_REPORT.md)**](docs/PORTFOLIO_BENCHMARK_REPORT.md)。

| 评估维度 | 核心指标 | 优化前基线 | 优化后实测 | 提升 / 达标说明 |
|---|---|---:|---:|---|
| **自然语言理解（80 条基准）** | 复杂条件综合准确率 | 67.50% | **100.00%** | **+32.50%**（0 失败） |
| **安全与归属（80 条基准）** | 过敏保留率 / 成员归属准确率 | 92.86% / 11.11% | **100.0% / 100.0%** | **+88.89%** 成员归属 |
| **未见开放域盲测（30 条）** | 盲测准确率 / 过敏保留 / 幻觉率 | — | **96.67%** / **100%** / **0%** | 29/30 通过，防规则过拟合 |
| **真实 RAGFlow 检索（93 条）** | `Hit@10` / `Precision@10` | 81.72% / 50.32% | **98.92% / 71.42%** | **+17.20% / +21.10%** |
| **检索排序质量（93 条）** | `MRR` / `NDCG@10` | 0.7031 / 0.6731 | **0.9512 / 0.9086** | 精确菜名 Top-1 **100%** |
| **检索对最终菜单贡献** | 并行分槽 RRF + 检索优先控钠 | 38.30% | **60.59%** | **+22.29%**，首份菜单 `P95 = 1.61s` |
| **在线多并发（1 / 5 / 10 并发）** | 5 并发 `P50` / 跨会话串扰 | 8,639 ms / 0 | **2,658 ms / 0** | **P50 -69.2%**，0 报错，0 串扰 |
| **自动化回归 & CI 门禁** | `pytest` + 离线基准门禁 | 5 项 | **49 passed** | 每次 Push 自动跑全量门禁 |

---

## 三、系统架构与核心工程亮点

```mermaid
flowchart LR
    U[用户多轮自然语言] --> NLU[统一语义理解 app/nlu.py<br/>成员归属/否定作用域/指代/减员消歧]
    NLU --> SP[确定性安全候选池<br/>过敏/忌口/餐次/菜系/做法过滤]
    NLU --> PQ[正向查询重构 app/retrieval_pipeline.py<br/>剥离负向词 + 动态召回 48~128]
    PQ --> V1[RAGFlow 主向量检索]
    PQ --> V2[并行分槽互补检索<br/>素菜/汤羹/主食]
    V1 --> RRF[安全交集 + RRF 融合重排<br/>语义分 + 结构化匹配 + 营养完整度]
    V2 --> RRF
    SP --> RRF
    RRF --> PL[整餐组合规划 + 检索池优先控钠/控热<br/>asyncio.to_thread 卸载]
    PL --> VAL[确定性硬约束复检 & 约束报告<br/>app/constraint_report.py]
    VAL --> OUT[首份安全菜单返回 P50 0.98s / P95 1.61s]
    OUT -. 异步 Semaphore 限流 .-> EXP[后台说明生成 + JSON 契约/防幻觉校验<br/>app/agent_tasks.py]
    VAL --> OBS[脱敏全链路执行时间线<br/>app/execution_trace.py]
```

### 面试可深挖的 5 个核心技术设计

1. **安全优先的「确定性内核 + 受控大模型」双层架构**
   * 过敏原（含衍生食材映射）、忌口、疾病禁忌、早午晚餐多标签、菜系与烹饪方式全部由确定性引擎硬过滤与终检，大模型**无权**绕过安全池或篡改菜名/营养数值。
   * 后台补充说明强制走 JSON Schema 结构化契约（按 `recipe_id` 绑定）+ 文本安全复检（拦截提及受限食材、擅自添菜、虚构“低钠/达标”标签），失败自动降级展示本地确定性理由。
2. **统一语义理解引擎（[app/nlu.py](app/nlu.py)）**
   * 覆盖复杂多人与成员合并去重（如 `今天我爸妈和我女朋友一起吃饭，我爸有高血压，我妈不能吃海鲜，我女朋友最近减肥，我什么都可以，安排四菜一汤，半小时内做完`）、同句 `他/她` 消解、例外作用域（`除了我爸，其他人都能吃辣`）、双重否定与细粒度排除（`不是不吃鱼`、`鸡肉可以，鸡皮就算了`）、相对锁菜换其余（`上一道挺好的，另外两个换掉`）及减员指代歧义安全反问（`他不吃了，剩下我们三个`）。
3. **正向多槽位并行 RRF 检索（[app/retrieval_pipeline.py](app/retrieval_pipeline.py)）**
   * 解决传统向量检索的「负向词污染」（直接拿「海鲜过敏」去向量检索反而召回海鲜菜）：先剥离过敏/忌口/疾病/成员噪音构造纯正向查询，再按约束复杂度动态调整召回窗口（48–128），多菜场景并行拉取互补菜型（素菜/汤羹/主食）并做安全交集 RRF 融合重排，将最终菜单检索贡献率从 **38.30% 提升至 60.59%**。
4. **高并发防阻塞与全链路脱敏可观测性（[app/execution_trace.py](app/execution_trace.py)）**
   * 通过多并发压测定位单进程事件循环 CPU 阻塞与后台说明争用问题，将规划与控钠搜索移入 `asyncio.to_thread` 并对后台说明加 `Semaphore(2)` 限流，5 并发 `P50` 下降 **69.2%**；同时为每次请求输出脱敏 `execution_timeline`（零健康 PII、零密钥），精准记录各阶段耗时、数量与降级原因。
5. **可溯源营养证据账本与核心服务解耦**
   * 区分「已核验达标 / 已知超限 / 数据不足待核验」，支持原料级增量失效复用；原 3,400+ 行单体 `service.py` 已拆分为 `recommendation_flow.py`、`chat_router.py`、`agent_tasks.py`、`retrieval_pipeline.py`、`constraint_report.py`、`nlu.py`、`execution_trace.py`、`evaluation.py` 等高内聚模块。

---

## 四、快速启动与一键验证

### 1. 本地 Python 启动（推荐，默认离线零费用）
需要 Python 3.11+：
```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8003
```
启动后访问：
* 交互工作台：`http://127.0.0.1:8003/`
* OpenAPI 文档：`http://127.0.0.1:8003/docs`
* 健康检查：`http://127.0.0.1:8003/health`

### 2. Docker 一键启动
```bash
docker compose up --build -d --wait
python scripts/smoke.py
```
> 若需接入本地 RAGFlow 知识库、画布或 Redis 会话，请参考 [本地 RAGFlow 接入指南](docs/RAGFLOW.md) 与 [完整恢复指南](docs/RAGFLOW_RESTORE.md)，将 [.env.example](.env.example) 复制为 `.env` 后填入你自己的本地配置。

### 3. 一键复跑测试、100 条基准与并发压测
```bash
# 1. 全量 49 项自动化测试（离线零费用）
python -m pytest -q

# 2. 100 条独立基准评估（支持 --mode local 离线 / --mode live 真实 RAGFlow）
python scripts/eval_retrieval_recall.py --mode local

# 3. 30 条未见开放域与对抗盲测集
python scripts/eval_blind_nlu.py

# 4. 在线多并发压测与后台说明基准（需先启动 8003 服务）
python scripts/benchmark_concurrency.py --url http://127.0.0.1:8003 --levels 1,5,10 --requests 15
python scripts/ab_explanation_benchmark.py --url http://127.0.0.1:8003
```

---

## 五、代码与文档导航

| 模块分类 | 核心文件 |
|---|---|
| **文档与战报** | [量化基准与架构战报](docs/PORTFOLIO_BENCHMARK_REPORT.md) · [系统架构](ARCHITECTURE.md) · [技术审计](PROJECT_AUDIT.md) · [测试报告](TEST_REPORT.md) · [部署与回退](DEPLOYMENT.md) · [数据与署名](docs/DATA_AND_CREDITS.md) |
| **Web / SSE 与前端** | [app/main.py](app/main.py)、[app/openai_compat.py](app/openai_compat.py)、[app/static_8003/](app/static_8003/) |
| **NLU 与多轮对话** | [app/nlu.py](app/nlu.py)、[app/intent.py](app/intent.py)、[app/dialogue.py](app/dialogue.py)、[app/chat_router.py](app/chat_router.py) |
| **RAG 与推荐规划** | [app/retrieval_pipeline.py](app/retrieval_pipeline.py)、[app/retrieval.py](app/retrieval.py)、[app/recommendation_flow.py](app/recommendation_flow.py)、[app/planner.py](app/planner.py)、[app/sodium.py](app/sodium.py) |
| **安全、说明与可观测性** | [app/constraints.py](app/constraints.py)、[app/constraint_report.py](app/constraint_report.py)、[app/agent_tasks.py](app/agent_tasks.py)、[app/explanation.py](app/explanation.py)、[app/execution_trace.py](app/execution_trace.py)、[app/audit_log.py](app/audit_log.py) |
| **营养账本与评估基准** | [app/nutrition_evidence.py](app/nutrition_evidence.py)、[app/nutrition_ledger.py](app/nutrition_ledger.py)、[app/evaluation.py](app/evaluation.py)、[data/eval_benchmark_100.json](data/eval_benchmark_100.json)、[data/eval_blind_adversarial_30.json](data/eval_blind_adversarial_30.json) |
| **CI 与测试套件** | [.github/workflows/ci.yml](.github/workflows/ci.yml)、[tests/](tests/) |
