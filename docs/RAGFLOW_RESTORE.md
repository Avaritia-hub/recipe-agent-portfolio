# 从零恢复食谱 Agent 和 RAGFlow

适用于原电脑或原 RAGFlow 实例已不可用的情况。克隆此仓库，或从 [v1.1.2 发行页](https://github.com/Avaritia-hub/recipe-agent-portfolio/releases/tag/v1.1.2) 下载完整恢复包。所需的项目数据、画布和导入工具都在其中。

| 需要恢复的内容 | 仓库位置与说明 |
| --- | --- |
| 食谱 Agent、前后端和运行数据 | 根目录的 Python、Docker 启动方式、2,000 道应用菜谱、营养账本重建数据及回归测试 |
| 原部署实际使用的 RAGFlow 食谱语料 | [41 批 CSV](../ragflow/datasets/recipes)，含 1,574 条唯一菜谱记录及原菜谱 ID |
| RAGFlow 膳食安全规则 | [食材别名、过敏和疾病限制](../ragflow/datasets/safety/meal-safety-rules.md) |
| 画布 | [脱敏 DSL](../ragflow/workflow.json)，含 6 个节点与 5 条连线，保留提示词、检索配置和记忆节点 |
| 健康档案检索 | [50 条比赛脱敏档案](../ragflow/datasets/profiles/competition-health-profiles.csv)，另附 [50 条合成例子](../ragflow/examples/demo-health-profiles.csv) |
| 本地基础服务 | 使用 RAGFlow 官方 Compose 创建数据库、文档索引、对象存储和缓存，再导入数据生成索引 |

这是用于重新部署的公开版。档案检索默认使用比赛提供的脱敏档案，记忆库从空白开始。实际用户的健康记录、历史会话、凭据、账户和已建的向量索引属于原实例的私有状态。公开版通过重新解析语料生成自己的索引。文件哈希和数量见[清单](../ragflow/manifest.json)。

## 1. 启动一套独立 RAGFlow

旧版应用的画布调用使用 RAGFlow 0.25 系列 API。恢复原画布链路时，以原部署使用的公开基础版本 **v0.25.6** 为起点。部署到可长期使用的环境前，请先验证升级后的 API 兼容性。新版 RAGFlow 可按[基础检索接入指南](RAGFLOW.md)使用，其 1.0 工作流调用接口与 0.25 系列存在区别。[RAGFlow v0.25.6](https://github.com/infiniflow/ragflow/releases/tag/v0.25.6) · [上游升级说明](https://ragflow.io/docs/upgrade_from_v0_to_v1)

在食谱仓库之外克隆 RAGFlow。在它自己的 `docker/.env` 中将镜像设为 `infiniflow/ragflow:v0.25.6`，配置宿主机端口与本机凭据，再运行 Compose。

```bash
git clone --depth 1 --branch v0.25.6 https://github.com/infiniflow/ragflow.git ragflow-server
cd ragflow-server/docker
docker compose -f docker-compose.yml up -d
```

在新实例注册自己的账号。配置一个支持中文的 Embedding 模型及一个 Chat 模型，并生成该实例的 RAGFlow API Key。

## 2. 恢复三个数据集

在 RAGFlow 创建三个数据集并选择同一个 Embedding 模型。食谱与档案用 **Table** 解析器，膳食安全规则用 **General**。通过网页分别上传上表的文件，或回到本仓库根目录并运行下列命令。先按 [README](../README.md#python-启动) 安装 Python 依赖。将示例中的地址和 ID 替换成自己的值。

```bash
python -m scripts.ragflow_import --base-url http://127.0.0.1:9380 --dataset-id RECIPE_ID --input-dir ragflow/datasets/recipes
python -m scripts.ragflow_import --base-url http://127.0.0.1:9380 --dataset-id SAFETY_ID --input-dir ragflow/datasets/safety
python -m scripts.ragflow_import --base-url http://127.0.0.1:9380 --dataset-id PROFILE_ID --input-dir ragflow/datasets/profiles
```

导入脚本会提交解析任务。等待解析完成后，分别搜索一条菜名、一个过敏原和一条比赛档案 ID，确认检索命中。若要复现画布的知识图谱选项，在支持该功能的 RAGFlow 上为食谱和膳食安全规则数据集配置并生成知识图谱，再启用该检索节点的知识图谱选项。图谱来自上述数据集，生成时使用下载者配置的模型。原项目使用的实体类型和构图设置见 [GraphRAG 配置](../ragflow/graphrag-settings.json)。

## 3. 恢复画布和记忆配置

创建一个新的 Memory，配置 Raw、Semantic、Episodic 三种类型，并选择当前实例的 Embedding 和 Chat 模型。[RAGFlow Memory 配置](https://ragflow.io/docs/configure_memory)

方式一是在 RAGFlow 的 Agent 页面导入 [workflow.json](../ragflow/workflow.json)，再按下表重新选择资源。方式二是执行下面的绑定脚本，生成已填好新资源 ID 的 DSL 后再导入。脚本生成的文件放在 Git 忽略的 `var/` 目录。

| 节点 | 在新实例中绑定 |
| --- | --- |
| 菜谱与膳食安全规则 | 食谱、膳食安全规则两个数据集 |
| 演示健康档案 | 比赛脱敏档案数据集 |
| 长期记忆检索、回复与记忆写入 | 同一个新 Memory |
| 膳食说明 Agent | 新实例的 Chat 模型 |

```bash
python -m scripts.ragflow_workflow --recipe-dataset RECIPE_ID --safety-dataset SAFETY_ID --profiles-dataset PROFILE_ID --memory-id MEMORY_ID --chat-model "MODEL@PROVIDER" --output var/ragflow-workflow.json
```

保存并运行一次画布，再按目标版本界面发布。RAGFlow 工作流导入会携带组件与连接，数据集、模型和记忆要在新实例重新绑定。[上游导入说明](https://ragflow.io/docs/import_and_export_agents)

## 4. 启动食谱 Agent 并验证两条链路

将 `.env.example` 复制为本地 `.env` 后填写 RAGFlow 地址、自己的 API Key 和新 ID。设置 `RAGFLOW_ENABLED=true`，`RAGFLOW_DATASET_IDS` 填食谱数据集 ID，`RAGFLOW_HEALTH_RULES_DATASET_ID` 填安全规则数据集 ID。需要从应用调用画布补充说明时，设置 `RAGFLOW_AGENT_ENABLED=true`，`RAGFLOW_AGENT_ID` 填新建的画布 ID。记忆由画布节点绑定，应用的独立 `RAGFLOW_MEMORY_ENABLED` 可保持 `false`。如果应用运行于 Docker Desktop，使用容器可访问的宿主机地址。示例见[基础接入配置](RAGFLOW.md#3-启用食谱-agent-的向量检索)。

按 README 启动应用，用 `python scripts/smoke.py` 验证菜单和营养。发起一次网页推荐，查看推荐结果中的 `retrieval_trace` 与画布补充说明状态。也可以先独立运行画布，再在应用里检查约束校验、指定换菜和营养追问。

本发行版核验了语料内容、菜谱 ID、画布拓扑和资源重绑逻辑，并通过项目本地测试。真实 RAGFlow 从空实例解析全部语料并运行画布仍需要在目标环境验收。
