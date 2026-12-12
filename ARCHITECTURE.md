# 膳食规划的实际架构

```mermaid
flowchart TD
  UI["static_8003 · HTML / CSS / JS"] -->|POST chat| API["main.py · FastAPI / Pydantic"]
  UI -->|任务 SSE 或轮询| Tasks["后台说明任务"]
  Client["兼容客户端"] --> Compat["openai_compat.py"] --> API
  API -->|chat 或 chat/stream| C["service.chat · 同会话进程内锁"]
  API -->|recommendations| R["service._recommend"]
  C <--> S["sessions.py · 内存 LRU / Redis"]
  C <--> M["可选 ragflow_memory"]
  C --> I["intent / dialogue / conversation_state"]
  I <--> L["可选 DialogueModel · 结构化判读"]
  I --> Q["chat_qa · 当前或历史菜单问答"]
  I --> R
  R --> F["constraints / food_identity · 逐人过滤"]
  R --> T["retrieval · 并行预取"]
  T --> V["RAGFlow 混合检索"]
  T --> K["本地词项检索或回退"]
  V --> A["ID 映射与安全池交集"]
  K --> A
  F --> A
  A --> P["planner · 配额、锁菜、偏好、组合搜索"]
  P <--> L
  P --> G["空集时有条件尝试生成候选"]
  G --> H["原料、菜型、用量和硬限制复检"]
  P --> H
  H --> N["nutrition / sodium · 整餐与逐人估算"]
  N --> O["response_text / result_status / 证据"]
  O --> API
  O --> Tasks
  Tasks <--> S
  Tasks --> E["RAGFlow 画布或直接模型"]
  E --> X["explanation 校验、纠正或降级"]
  X --> Tasks
  D["recipes.csv + metadata + meal_types"] --> B["catalog / classification / recipe_quality"]
  U["成分表、密度、因子和估算规则"] --> W["nutrition_evidence / estimates / ledger"]
  W --> B
  B --> F
  B --> K
  B --> N
  J["ragflow/datasets + workflow.json"] -->|显式导入和绑定| V
  J --> E
  C --> Z["audit_log · 本地 JSONL"]
```

## 边界与数据流

* 应用是单体 FastAPI。dependencies.get_service 在进程内缓存目录、规则、规划器和客户端。profiles 读取随包档案。应用没有直接读写 MySQL 菜谱表。当前独立 RAGFlow 栈含 MySQL、Elasticsearch、Valkey 和 MinIO，应用经 HTTP 访问。Compose 默认仅部署应用。
* 主数据是本地 CSV，目录加载时构造本地 ID、食材身份、餐次与菜型。账本按来源、规则与所用成分指纹增量复核，临时文件写入后替换。离线估算和原料投入、每份、熟重每百克有不同口径。未知值不能当零。默认规划克重不能当实测熟重。
* ragflow_import 与 ragflow_workflow 是运维脚本，不会随每次启动同步。RAGFlow 分片、向量生成、索引由外部服务执行。应用的 fetch_chunks 请求权重 0.3、相似度阈值 0.1，resolve_chunks 再根据目录与候选权限映射。知识图谱取决于配置。召回条数不能证明相关性，最终组合也可能来自本地补池。
* 对话由 Python 显式调度。规则先判意图、解析成员与条件，模型可输出带原文证据的结构化决策、候选顺序和审查建议。DialogueModel 的调用预算只覆盖该模块。画布、记忆及后台解释另计。没有在应用层注册供模型自由调用的工具集合。可选生成候选须与目录菜分开标识。
* SessionState 持有成员、来源、份量、锁定项、历史菜单、条件事件和问答。只读问题走 chat_qa，变更走更新与重新规划。局部替换会带上保留项，并不保证每次只计算一道菜。进程内锁不覆盖多个 worker。
* 网页正常入口等待 POST 返回整份结构化菜单，再订阅任务事件。chat/stream 先 accepted，后 menu_ready，有任务才有状态事件。recommendations/stream 为 accepted 和 result。兼容接口将已生成文本分块。均不可将 accepted 计为模型首字。客户端重连读取当前状态，无持久事件回放保证。
* 审计日志、营养账本和会话生命周期独立。审计字段用于定位调用与降级，不能提供完整的分布式追踪。
## 本次基线复核

2026-12-12 09:47 更新后重新校对调用点。planner.choose 增加了选择逻辑，service._chat 在重复菜单且营养未达标时可能再次调用 recommend。注意审查前的选择、补池与后处理产生的耗时均在规划链路，不应全部归入向量检索。nutrition_estimates 对干粮占非水投入至少一半的主食按生重参考值估份。chat_qa 同时处理换菜历史与配料问题。以上不改变模块间连接。
