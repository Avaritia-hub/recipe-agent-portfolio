# 膳食规划部署与回退

## 复现范围

在一个干净的仓库副本中执行。Python 3.11 及以上，实测 Windows Python 3.13 和 Linux 镜像 Python 3.12。使用可选 env_file 需要 Compose 2.24+。离线模式指运行推荐时无需模型，首次安装依赖或拉取镜像仍需联网或本地缓存。生产依赖有版本范围，尚未锁定所有间接依赖。

本地源码版与 Docker 版二选一。先确认端口空闲。当前电脑 8003 已有进程时可用 8010 做对照。不要把现有个人 .env、ZIP、var 或数据卷带进演示副本。

## 最短 Docker 路径

```bash
docker compose config -q
docker compose up --build -d --wait
python scripts/smoke.py --base http://127.0.0.1:8003
```

端口占用时 PowerShell 先执行 `$env:DEMO_PORT="8010"`，并相应更改 smoke 地址。宿主机端口映射到容器 8000。若只提供 Docker，可用浏览器访问 /health、/ 和 /docs。日常停止用 `docker compose down`，保留命名卷。不要用清卷操作排查常规故障。

## Python 运行

Windows PowerShell 在仓库根目录执行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8003
```

Linux 或 macOS 将解释器改为 `.venv/bin/python`。另开终端运行 smoke.py。editable install 需要保留源码及同级 data，当前 wheel 仅声明静态资源，不能把独立 wheel 当作完整数据发行包。

## 运行配置

|用途|设置和注意点|
|---|---|
|基础模式|无需 .env。CSV、本地候选池、规则和内存会话可用。启动检查 var/nutrition-ledger/current.json，目录须可写|
|知识检索|参考 [.env.example](.env.example)，启用 RAGFLOW_ENABLED，配置 RAGFLOW_BASE_URL、RAGFLOW_API_KEY、RAGFLOW_DATASET_IDS。容器内 127.0.0.1 指向容器自身|
|后台说明|配置自己的画布 ID、模型和凭据并启用 RAGFLOW_AGENT_ENABLED。与 DIALOGUE_MODEL_ENABLED 独立。外部调用可能计费|
|会话|默认内存，重启会丢失。设置 REDIS_URL 前单独创建实例或隔离命名空间。Redis 故障回落本地时健康状态降级。单进程部署，多副本需要分布式锁及独立任务队列|
|隐私|默认本机访问。EXPOSE_DEBUG_SESSION_DETAILS 保持关闭。API_AUTH_TOKEN 适合可信调用方或代理注入，网页和 EventSource 不会自动带自定义密钥，不要把密钥写入 JS。会话归属一致性不能代替登录鉴权|
|输出|审计在 var/audit，需配置访问限制和轮转。不要公开日志、访问信息、用户会话及私有记忆|

## 连接自己的 RAGFlow

按 [恢复说明](docs/RAGFLOW_RESTORE.md) 与 [导入说明](docs/RAGFLOW.md) 操作。先启动独立 RAGFlow，配置可用的对话及嵌入模型，再导入资料、等待解析、校验条数、重绑画布中的数据集和空白记忆、发布后再填应用配置。仓库的 Compose 不启动这些依赖。个人记忆不属于公开恢复数据。不要同时导入两种格式的同一批菜谱。

启动后先查 /health，再用合成文本调用 /api/v1/chat。检查 retrieval_trace.mode、fallback_reason、selected_from_retrieval_count，检查返回的 request_id 对应任务是否 completed。健康页的配置标志不证明远程模型可用。可选运行 `python scripts/eval_retrieval_recall.py`，会执行真实请求并可能计费。

## 变更和排障

* 旧会话漏记的过敏不会自动补回，请开新餐重新输入。聊天后续携带相同 user_id。读取或删除有归属会话通过 X-User-ID 传递，沿用归属会话的结构化推荐也需要此头。匿名网页无需变化。
* 422 时检查消息、人数、菜数和字段。纯空白无有效操作或超过 4000 字符不接受。网页限制 500 字符。自然语言人数与接口上限需区分，当前规划最多按 10 人处理。
* 营养未知时分别查账本失败数、field_missing_ingredients、份量来源、覆盖和临床证据资格。保留旧卷，禁止伪造指纹或用零填补未知。
* 说明变慢时分开记录首菜单和任务终态。代理须支持 event-stream 且关闭缓冲。断线后用任务查询核对当前状态，无全事件重放。
* 使用单独目录和端口验证新版本后再切换。Python 进程需要重新启动才能加载后端改动。回退时使用上一版代码或镜像，保留原配置、卷及数据，本次不需要数据库迁移。
* 公开前从白名单导出，在干净目录复跑测试。检查实际待提交路径及 Git 历史，确认比赛数据与第三方许可。忽略文件不能清除已跟踪的历史。
