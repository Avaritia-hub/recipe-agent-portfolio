# 接入本地 RAGFlow

食谱 Agent 和 RAGFlow 是两个服务。食谱 Agent 默认用本地菜谱就能运行。想使用 RAGFlow 向量检索时，先部署本地 RAGFlow，再把本仓库的菜谱导入自己的数据集。约束复检、菜单规划和营养账本仍在食谱 Agent 中运行。

## 1. 准备本地实例和数据集

1. 按 [RAGFlow 官方 Docker 启动指南](https://github.com/infiniflow/ragflow/blob/main/docs/quickstart.mdx) 启动实例。已有本地实例可直接使用。
2. 登录自己的 RAGFlow，在模型设置中添加可用的中文或多语种 **Embedding 模型**。新建专用菜谱数据集，选择该模型和内置 **General** 解析器。菜谱检索只需要 Embedding 模型。
3. 从数据集页面的地址栏复制 Dataset ID，然后用自己账号的 API 设置生成 RAGFlow API Key。API Key 只用于你的本地配置。

## 2. 导入菜谱

**方式 A · 网页导入。** 下载 [RAGFlow 菜谱导入包](https://github.com/Avaritia-hub/recipe-agent-portfolio/releases/download/v1.0.0/ragflow-recipes-v1.0.0.zip)，解压后分批上传其中的 TXT 文件，再在数据集中启动解析。每道菜是一个文件，文件名和正文均保留原始菜谱 ID。

**方式 B · 脚本批量导入。** 在仓库根目录先按 [README](../README.md#python-启动) 安装 Python 依赖。示例使用 RAGFlow 的宿主机端口 `9380`，请按实际情况替换。将 `YOUR_DATASET_ID` 替换为步骤 1 中的 ID。

```bash
python -m scripts.ragflow_import --base-url http://127.0.0.1:9380 --dataset-id YOUR_DATASET_ID --limit 5
python -m scripts.ragflow_import --base-url http://127.0.0.1:9380 --dataset-id YOUR_DATASET_ID
```

脚本在终端隐藏输入 Key，也可以读取环境变量 `RAGFLOW_API_KEY`。首次建议先导入 5 道确认解析成功，再导入全部。重跑时识别同名已上传文件，并为未开始解析的文档补发解析任务。解析是异步的，在网页查看完成状态和分块数。若解析失败，请检查 Embedding 配置，再在 RAGFlow 重试失败的文档。[RAGFlow 文档和解析 API](https://ragflow.io/docs/http_api_reference)

也可以用 `python -m scripts.ragflow_import --export-dir var/ragflow-recipes` 从仓库菜谱重新导出 TXT，无需网络或 Key。

## 3. 启用食谱 Agent 的向量检索

将 `.env.example` 复制为本地的 `.env`，填写这些配置。

```dotenv
RAGFLOW_ENABLED=true
RAGFLOW_BASE_URL=http://127.0.0.1:9380
RAGFLOW_API_KEY=
RAGFLOW_DATASET_IDS=
RAGFLOW_AGENT_ENABLED=false
```

- 在 `RAGFLOW_API_KEY` 填自己的 Key。在 `RAGFLOW_DATASET_IDS` 填导入用的数据集 ID。
- 在宿主机用 Python 起食谱 Agent 时填 `127.0.0.1` 加实际端口。在 Docker Desktop 中运行食谱 Agent 时，改为 `http://host.docker.internal:9380` 加以替换实际端口。Linux Docker Engine 可通过两个容器共享的 Docker 网络，填 RAGFlow 服务名和容器监听端口。[Docker Desktop 宿主机访问说明](https://docs.docker.com/desktop/features/networking/networking-how-tos/#connect-a-container-to-a-service-on-the-host)
- Python 启动时重启应用进程。Compose 启动时执行 `docker compose up -d --wait` 重新加载配置。提交代码时使用 `.env.example`，个人 `.env` 由 Git 忽略。

## 4. 确认命中

先在 RAGFlow 数据集的检索测试中搜索一条已解析的菜谱全名。再到食谱 Agent 的 [API 页面](http://127.0.0.1:8003/docs) 发起一次新会话，查看 `recommendation.retrieval_trace`。其中 `mode=vector` 表示通过 RAGFlow 命中了可映射的安全候选。若是 `mode=local`，用该对象中的 `fallback_reason` 检查连接、授权、数据集或候选匹配状态。

恢复原 RAGFlow 画布、原食谱数据集、膳食安全规则和记忆配置时，使用[整套项目恢复指南](RAGFLOW_RESTORE.md)。
