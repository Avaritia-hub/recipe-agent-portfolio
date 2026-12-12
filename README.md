# 膳食规划 · 食谱 Agent

[![CI - Tests and Offline NLU/RAG Benchmark](https://github.com/Avaritia-hub/recipe-agent-portfolio/actions/workflows/ci.yml/badge.svg)](https://github.com/Avaritia-hub/recipe-agent-portfolio/actions/workflows/ci.yml)

面向家庭共餐的个性化膳食规划 Agent。用户用自然语言描述人数、菜系、过敏、忌口、疾病和烹饪限制，系统基于 2,000 条本地菜谱（1,574 条可推荐）结合**统一语义理解、正向多槽位 RRF 向量检索、确定性硬安全复检、逐人营养核算与脱敏执行时间线**规划菜单，并支持多轮局部换菜、锁菜与份量微调。项目源自浙江省大学生人工智能竞赛“方太”专项赛的团队作品。

![约束校验、局部换菜与逐人营养的实机演示](docs/demo.gif)

## 工程导览

[量化基准与架构战报](docs/PORTFOLIO_BENCHMARK_REPORT.md) · [架构图与调用链](ARCHITECTURE.md) · [技术审计与优化](PROJECT_AUDIT.md) · [测试报告](TEST_REPORT.md) · [部署及回退](DEPLOYMENT.md)

## 核心量化亮点（100 条独立基准 + 30 条未见盲测 + 在线多并发实测）

| 评估维度 | 核心指标 | 实测结果 |
|---|---|---|
| **自然语言理解（80 条基准）** | 复杂条件 / 过敏保留 / 成员归属 | 67.5% → **100.0%** / 92.9% → **100.0%** / 11.1% → **100.0%** |
| **开放域盲测（30 条未见口语）** | 盲测准确率 / 过敏保留 / 幻觉率 | **96.67%**（29/30）/ **100.0%** / **0.0%** |
| **真实 RAGFlow 检索（93 条 IR）** | `Hit@10` / `Precision@10` / `MRR` / `NDCG@10` | **98.92%** / **71.42%** / **0.9512** / **0.9086** |
| **检索对最终菜单贡献** | 并行分槽 RRF + 检索优先控钠 | **38.30% → 60.59%**（首份菜单 `P95 = 1.61s`） |
| **在线多并发（1 / 5 / 10 并发）** | 事件循环卸载 + 信号量限流 | **0% 错误 / 0 跨会话串扰**，5 并发 `P50` **8.64s → 2.66s (-69.2%)** |
| **自动化回归 & CI 门禁** | `pytest` + 离线基准门禁 | **49 passed, 0 failed**（[.github/workflows/ci.yml](.github/workflows/ci.yml)） |

原生 HTML、CSS 和 JavaScript 前端通过 FastAPI 调用 Python 规划器。默认本地运行，可选 RAGFlow 检索与后台解释、Redis 会话。营养为工程估算（保留已知值与缺失字段，绝不编造数值）；当前嘌呤无完整值，不能以菜单生成成功替代临床营养核验。详细实测数据与复跑口径见 [量化基准与架构战报](docs/PORTFOLIO_BENCHMARK_REPORT.md)。

## 可以直接体验

| 在同一对话中输入 | 可观察的行为 |
| --- | --- |
| 我对虾过敏，推荐三道粤菜晚餐。 | 从已有粤菜标签的菜谱中选菜，按食材校验虾过敏约束 |
| 把第二道换掉 | 替换第二道，保留第一道和第三道，重新校验仍生效的条件 |
| 另开一次对话，输入“帮我推荐一份适合高血糖患者的午餐。” | 查看菜单、逐人营养、营养覆盖率及逐菜证据 |
| 这个热量是不是有点高？ → 那能不能减少一点主食？ | 根据当前菜单回答热量问题，再调整主食份量并更新营养估算 |

### Docker 启动

需要 Docker 和 Compose v2.24 或更新版本。在仓库根目录执行

```bash
docker compose up --build -d --wait
python scripts/smoke.py
```

打开 [本地演示](http://127.0.0.1:8003)。如 8003 已占用，可在本机 `.env` 写入 `DEMO_PORT=8010`，并将下面的 HTTP 校验地址改为 8010。

### Python 启动

需要 Python 3.11 或更新版本。以下命令在仓库根目录执行。

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 用 .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8003
```

服务默认启用本地检索和内存会话，启动时生成 `var/nutrition-ledger/current.json`。打开 [交互界面](http://127.0.0.1:8003) 或 [API 文档](http://127.0.0.1:8003/docs)。在另一终端执行 `python scripts/smoke.py --base http://127.0.0.1:8003` 验证真实 HTTP。需要接入自己的 RAGFlow、模型或 Redis 时，可将 [配置模板](.env.example) 复制为 `.env`，再填写自己的资源信息。此项目默认绑定本地地址，公网部署需要额外设置访问控制。要将所附菜谱导入自己的 RAGFlow，可按[本地 RAGFlow 导入与连接指南](docs/RAGFLOW.md)操作。

## 在另一台电脑恢复整套项目

仓库包含原 RAGFlow 画布、原食谱和膳食安全规则语料、合成档案与导入工具。要在原实例不可用时重建应用和 RAGFlow，请按[完整恢复指南](docs/RAGFLOW_RESTORE.md)操作。

## 实际架构

```mermaid
flowchart LR
    UI["浏览器界面"] --> API["FastAPI 对话接口"]
    API --> Intent["意图解析与条件增量更新"]
    Intent <--> State["内存会话 / 可选 Redis"]
    Intent --> Check["逐人安全筛查与任务约束"]
    Catalog["本地菜谱与已有标签"] --> Check
    Check --> Retrieval["在合格候选中检索"]
    Remote["可选 RAGFlow 检索"] -.-> Retrieval
    Retrieval --> Plan["整餐规划 / 局部换菜"]
    Evidence["食材成分与用量证据"] --> Ledger["逐菜营养账本"]
    Ledger --> Plan
    Ledger --> Review["菜单复检与逐人营养估算"]
    Plan --> Review
    Review --> API
```

- **约束校验**　逐人核对过敏、禁用食材和疾病相关限制。明确指定的菜系依赖真实菜谱标签。软口味用于候选排序。若不存在合规菜单或营养证据不够，返回原因和对应的校验状态。
- **多轮换菜**　会话保留当前菜单、条件和历史。按序号换菜时优先局部替换，并返回保留和替换记录。营养追问读取当前菜单。
- **营养账本**　以原料用量、成分来源与份量为依据做估算，保留已知部分和缺失字段。账本记录关联食材成分依赖，新增无关成分时可以复用未受影响的菜品记录。
- **回归验证**　覆盖启动建账、过敏与地域标签、局部替换、同请求出不同组合、营养答疑、主食减量及食材级账本失效。

## 代码入口与验证

| 功能 | 入口 |
| --- | --- |
| HTTP / SSE 与左右分栏工作台 | [app/main.py](app/main.py)、[app/static_8003](app/static_8003) |
| 统一语义理解、对话路由与会话 | [app/nlu.py](app/nlu.py)、[app/intent.py](app/intent.py)、[app/dialogue.py](app/dialogue.py)、[app/chat_router.py](app/chat_router.py) |
| 正向 RRF 检索、推荐编排与规划 | [app/retrieval_pipeline.py](app/retrieval_pipeline.py)、[app/recommendation_flow.py](app/recommendation_flow.py)、[app/planner.py](app/planner.py) |
| 约束报告、后台说明与执行追踪 | [app/constraint_report.py](app/constraint_report.py)、[app/agent_tasks.py](app/agent_tasks.py)、[app/execution_trace.py](app/execution_trace.py)、[app/service.py](app/service.py) |
| 营养证据、账本与评估基准 | [app/nutrition_evidence.py](app/nutrition_evidence.py)、[app/nutrition_ledger.py](app/nutrition_ledger.py)、[app/evaluation.py](app/evaluation.py) |

```bash
python -m pytest -q
python scripts/eval_retrieval_recall.py --mode local
python scripts/eval_blind_nlu.py
```

## 测试数据与结果

发布版的回归使用合成对话、随仓库提供的 2,000 道菜谱和测试期间生成的临时营养账本。具体输入与断言见 [tests/test_showcase.py](tests/test_showcase.py)。

| 回归场景 | 测试数据或输入 | 核对结果 |
| --- | --- | --- |
| 启动建账 | 随仓库提供的 2,000 道菜谱 | 菜谱数和通过校验的账本记录数均为 2,000 |
| 过敏与菜系贯穿换菜 | “我对虾过敏，推荐三道粤菜晚餐。” → “把第二道换掉” | 换菜前后均为三道粤菜；第二道换出，第一道和第三道保留；虾过敏校验仍有效 |
| 重复推荐与只读追问 | 连续两次“一家四口，想吃清淡少油的晚餐” → “总热量多少？” | 两份菜单按菜名最多重合一道；询问热量时菜单保持不变 |
| 热量与主食份量 | “帮我推荐一份适合高血糖患者的午餐。” → “这个热量是不是有点高？” → “那能不能减少一点主食？” | 热量回复包含千卡数值；主食按 0.8 份调整，菜品保持不变 |
| 账本增量复核 | 用南瓜和一个初始成分未知的食材构造两道测试菜，再分别新增无关成分和缺失成分 | 新增无关成分时复用两条记录；补上缺失成分时仅重建受影响的一条 |

历史发布基线 `27945b2` 的 **5 项 pytest 回归和 Docker HTTP 校验均通过**。HTTP 校验从运行中的服务读取 2,000 条已校验账本记录，并完成三道粤菜推荐。[查看 GitHub Actions 运行记录](https://github.com/Avaritia-hub/recipe-agent-portfolio/actions/runs/47776273218)

复跑命令为 `python -m pytest -q`。启动服务后，用 [scripts/smoke.py](scripts/smoke.py) 进行 HTTP 校验。数据出处及营养估算口径见[数据和署名](docs/DATA_AND_CREDITS.md)。


## 后续规划

优先补齐可追溯的营养证据，建设多人否定与指代回放集、检索相关性标注和延时基线。随后逐步拆分对话状态更新与规划，增加跨进程任务恢复和身份认证。演示默认限本机使用，公开分发前请复核数据许可及私有文件排除清单。
