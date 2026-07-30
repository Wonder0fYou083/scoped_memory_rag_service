# Scoped Memory RAG

[English](README.md) | 简体中文

一个可部署的对话与语音智能体长期记忆服务。系统在会话结束后使用
DeepSeek 提取持久事实，依据可信元数据限定用户、游戏和队友作用域，
再通过千问向量与重排序模型，为后续智能体对话检索安全、相关的记忆上下文。

```mermaid
flowchart LR
    A["聊天 / 语音智能体"] --> B["Python SDK 或 REST API"]
    B --> C["记忆服务"]
    C --> D["抽取"]
    C --> E["作用域解析"]
    C --> F["去重 / 更新"]
    C --> G["检索 / 排序"]
    C --> H["生命周期管理"]
    D --> I["PostgreSQL + pgvector"]
    E --> I
    F --> I
    G --> I
    H --> I
```

详细原理见 [架构](docs/ARCHITECTURE.md)、[设计决策](docs/DESIGN_DECISIONS.md)
和[评测方法](docs/EVALUATION.md)。

## 系统架构

### 写入流程

1. 语音后端提交可信的 `ConversationSession` 及其事件列表。
2. `deepseek-v4-flash` 只生成语义字段，不能提供任何可信标识符。
3. 服务验证证据，并从会话元数据中解析用户、游戏和队友 ID。
4. 置信度与重要性策略过滤低质量或短期事实。
5. 确定性的别名规则统一记忆槽位和值。
6. `text-embedding-v4` 为通过筛选的记忆生成向量。
7. PostgreSQL 在事务中按
   `(user_id, scope, slot, game_id, teammate_id)` 执行槽位级 upsert；
   更新已有记忆时保留原始 `memory_id` 和 `created_at`。SQLite 只作为本地开发后端。

### 读取流程

1. 硬过滤确保用户身份与令牌绑定，并检查过期时间、游戏和队友上下文。
2. 余弦相似度选出语义 Top-N 候选。
3. `qwen3-rerank` 只对已经通过硬过滤的候选重新排序。
4. 最终分数综合语义相关性、作用域具体性、重要性、置信度和指数衰减的新近度：

   `S = 0.65·semantic + 0.05·scope + 0.15·importance + 0.10·confidence + 0.05·recency`

5. 低于 `min_score` 的结果会被拒绝。最终 Top-K 以不可信 JSON 记忆数据返回，
   可注入智能体的 system/developer 提示词。

## 最快部署方式

复制环境变量模板并配置密钥：

```bash
cp .env.example .env
openssl rand -hex 32  # 将其中一个输出用于 SCOPED_MEMORY_API_KEY
openssl rand -hex 32  # 将另一个不同的输出用于 SCOPED_MEMORY_JWT_SECRET
```

生产环境至少需要：

```dotenv
DEEPSEEK_API_KEY=...
DASHSCOPE_API_KEY=...
SCOPED_MEMORY_API_KEY=<后端主密钥>
SCOPED_MEMORY_JWT_SECRET=<另一个独立的 64 字符密钥>
SCOPED_MEMORY_AUTH_REQUIRED=true
POSTGRES_PASSWORD=<数据库强密码>
```

使用 Docker 启动：

```bash
docker compose up --build -d
curl http://localhost:8080/health/ready
```

Compose 会同时启动 PostgreSQL 与 pgvector，数据保存在
`scoped-memory-postgres` Docker 数据卷中。生产环境应在 8080 端口前
部署 TLS 反向代理或私有服务网格。

也可以在本地安装：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
scoped-memory-api serve
```

CLI 会自动加载项目根目录的 `.env`。OpenAPI 文档位于 `/docs`。

### Python SDK

```python
from scoped_memory import MemoryClient

async with MemoryClient(
    base_url="https://memory.example.com",
    api_key=user_access_token,
) as client:
    context = await client.retrieve(
        user_id=105,
        game_id=10,
        teammate_ids=[250],
        query="How should I coordinate with Bill?",
    )
```

SDK 包含显式超时、有限指数退避重试、托管会话帮助函数和隐私删除接口。
完整示例位于 `examples/chat_agent.py` 与 `examples/voice_agent.py`。

## 语音智能体如何接入

本服务现在负责完整的**记忆生命周期**：在服务端保存实时会话、从会话自动确定
检索作用域、返回可直接加入提示词的上下文，并在通话结束时提取持久记忆。现有语音
后端仍负责音频、语音识别、对话模型和语音合成。

运行流程如下：

```text
通话开始 -> 创建记忆会话
用户说话 -> 发送 turn -> 获取 prompt_messages -> 调用公司的智能体模型
智能体回复 -> 记录回复
通话结束 -> finalize -> DeepSeek 提取并 upsert 持久记忆
```

主密钥只能保存在可信后端中。针对当前已登录的终端用户签发短期访问令牌：

```bash
curl http://localhost:8080/v1/auth/token \
  -H "Authorization: Bearer $SCOPED_MEMORY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id":105,"ttl_seconds":900}'
```

后续所有请求都使用返回的 `access_token`。令牌中的 `sub` 是权威用户 ID。

### 1. 通话开始时创建会话

```bash
curl http://localhost:8080/v1/agent/sessions \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id":"call-123",
    "game_id":"cod",
    "participants":[
      {"speaker_ref":"bill","user_id":250,"display_name":"Bill"}
    ]
  }'
```

`session_id` 和时间戳可以省略，由服务端自动生成。

### 2. 一次请求发送识别文本并检索记忆

```bash
curl http://localhost:8080/v1/agent/sessions/call-123/turn \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "event_id":"stt-event-1",
    "speaker":"user",
    "content":"Which role should I play?"
  }'
```

把返回的 `prompt_messages` 数组放在发送给智能体模型的 messages 最前面。如果没有
足够相关的记忆，该数组为空。此接口会同时保存用户输入，并自动使用会话中经过认证的
用户、游戏和队友信息执行硬过滤。

### 3. 保存智能体生成的回复

```bash
curl http://localhost:8080/v1/agent/sessions/call-123/events \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "event_id":"agent-event-1",
    "speaker":"agent",
    "content":"You usually prefer the sniper role."
  }'
```

每轮重复步骤 2 和 3。重试时使用稳定的事件 ID；内容相同的重试具有幂等性，同一 ID
对应不同内容则会被拒绝。

### 4. 通话结束时完成会话

```bash
curl http://localhost:8080/v1/agent/sessions/call-123/finalize \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{}'
```

完成操作具有幂等性。DeepSeek 读取服务端保存的完整会话，但可信 ID 始终只来自经过
认证的会话元数据。旧的批量 `/v1/sessions/finalize` 和直接检索
`/v1/memories/retrieve` 接口继续保留，供已经自行保存会话记录的后端使用。

## API 列表

| 方法 | 路径 | 权限／用途 |
|---|---|---|
| `POST` | `/v1/auth/token` | 主密钥；签发用户令牌 |
| `POST` | `/v1/agent/sessions` | `memory:write`；创建托管通话 |
| `GET` | `/v1/agent/sessions/{id}` | `memory:read`；查看通话状态 |
| `POST` | `/v1/agent/sessions/{id}/turn` | 读 + 写；保存输入并检索上下文 |
| `POST` | `/v1/agent/sessions/{id}/events` | `memory:write`；保存智能体／队友输出 |
| `POST` | `/v1/agent/sessions/{id}/finalize` | `memory:write`；通话结束后提取一次 |
| `POST` | `/v1/sessions/finalize` | `memory:write`；提取并 upsert 记忆 |
| `POST` | `/v1/memories/retrieve` | `memory:read`；检索提示词上下文 |
| `GET` | `/v1/memories` | `memory:read`；列出用户记忆 |
| `GET` | `/v1/memories/export` | `memory:read`；导出用户数据 |
| `PATCH` | `/v1/memories/{id}` | `memory:write`；修正记忆或修改过期时间 |
| `DELETE` | `/v1/memories/{id}` | `memory:delete`；删除单条记忆 |
| `DELETE` | `/v1/memories` | `memory:delete`；确认后删除全部记忆 |
| `DELETE` | `/v1/user-data` | `memory:delete`；删除记忆、会话及原始事件 |
| `POST` | `/v1/memories/reindex` | `memory:write`；持久化新的向量 |
| `GET` | `/health/live` | 进程存活检查 |
| `GET` | `/health/ready` | 数据库就绪检查 |
| `GET` | `/metrics` | 主密钥；Prometheus 文本指标 |

如需签发带删除权限的令牌，请显式请求对应 scope：

```json
{"user_id":105,"scopes":["memory:read","memory:write","memory:delete"]}
```

删除全部记忆时，请求体必须为：

```json
{"confirmation":"DELETE ALL MEMORIES"}
```

删除全部用户数据则必须传入 `{"confirmation":"DELETE ALL USER DATA"}`。

## 运维操作

PostgreSQL 生产环境应使用托管快照或 `pg_dump`。以下命令只用于 SQLite 开发后端：

```bash
scoped-memory-api backup --output backups/memory-$(date +%F).sqlite3
```

本地诊断时可以通过 CLI 签发令牌：

```bash
scoped-memory-api issue-token --user-id 105 --scope memory:read
```

PostgreSQL 使用打包 SQL 文件和 `schema_migrations` 管理版本；SQLite 使用
`PRAGMA user_version`。请求日志采用 JSON 格式，并包含请求 ID、状态码和延迟。
`/metrics` 暴露请求计数、延迟总和以及重排序降级次数。默认情况下，每个已认证主体
每分钟最多请求 600 次。

## 配置项

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` | 记忆提取模型 |
| `DASHSCOPE_EMBEDDING_MODEL` | `text-embedding-v4` | 稠密向量模型 |
| `DASHSCOPE_RERANK_MODEL` | `qwen3-rerank` | 千问文本重排序模型 |
| `DASHSCOPE_BASE_URL` | `.../compatible-mode/v1` | 向量 API 地址 |
| `DASHSCOPE_RERANK_BASE_URL` | `.../compatible-api/v1` | `qwen3-rerank` API 地址；账号要求时改成业务空间地址 |
| `SCOPED_MEMORY_API_KEY` | 必填 | 后端主密钥 |
| `SCOPED_MEMORY_JWT_SECRET` | 必填 | HS256 签名密钥，至少 32 个字符 |
| `SCOPED_MEMORY_JWT_ISSUER` | `scoped-memory-rag` | 必须匹配的令牌签发者 |
| `SCOPED_MEMORY_JWT_AUDIENCE` | `voice-agent` | 必须匹配的令牌受众 |
| `SCOPED_MEMORY_REQUESTS_PER_MINUTE` | `600` | 每个身份每分钟请求上限 |
| `SCOPED_MEMORY_DATABASE` | `data/scoped_memory.sqlite3` | SQLite 文件路径 |
| `SCOPED_MEMORY_DATABASE_URL` | 未设置 | PostgreSQL URL；设置后优先于 SQLite |
| `POSTGRES_PASSWORD` | `change-me` | Compose 数据库密码；生产环境必须修改 |
| `SCOPED_MEMORY_HALF_LIFE_DAYS` | `30` | 新近度半衰期 |
| `SCOPED_MEMORY_ALLOW_RERANK_FALLBACK` | `true` | 千问重排序失败时回退到余弦相似度 |
| `SCOPED_MEMORY_OFFLINE` | `false` | 开发时使用本地检索提供器 |

## 验证与测试

```bash
pytest -q
python benchmark/run_benchmark.py --users 100
python benchmark/run_eval.py --live
python benchmark/run_scientific_eval.py
python benchmark/run_scientific_eval.py --live-extraction
python benchmark/run_scientific_eval.py --live-retrieval
```

测试覆盖持久化、数据库迁移与备份、令牌绑定与过期、限流、记忆生命周期、导出与
删除、向量重建、提示词注入、伪造身份、队友歧义、提供器异常、主动放弃召回和
端到端 HTTP 调用。

包含 900 条记忆的确定性基准结果记录在
`benchmark/results/offline_latest.json`。多语言／对抗性评测数据位于
`benchmark/data/eval_cases.json`；使用 `--live` 可测量真实千问模型的质量和
网络延迟。

已记录的千问在线评测结果位于 `benchmark/results/live_eval_latest.json`：
13 条多语言／对抗性查询的 Recall@1 和 Recall@3 均为 1.0，主动放弃准确率为
1.0，禁止作用域命中数为 0，检索 p95 延迟为 318 ms。

新增的 120 案例科学评测记录在
`benchmark/results/scientific_live_latest.json`：100 个持久事实和 20 个瞬时对话中，
实测抽取 precision/recall、scope accuracy 和 slot accuracy 均为 1.0，抽取 p95
为 1.473 秒，67,730 tokens 按记录的 2026-07-28 单价估算共 $0.004424。
100 查询的真实 provider 评测使用 `text-embedding-v4` 和 `qwen3-rerank`，重排失败数
为 0：重排将 Recall@1 从 0.78 提升到 0.90，Recall@5 为 1.0，禁止作用域命中为 0，
最终检索 p95 为 559 ms。以上是合成数据结果，不是生产 SLA；指标定义与限制见
[评测方法](docs/EVALUATION.md)。发布前必须人工完成
[公开发布检查表](PUBLISHING_CHECKLIST.md)，代码无法替你确认公司所有权或授权。
逐项需求证据见[完成度审计](docs/COMPLETION_AUDIT.md)。面试表述与系统学习顺序见
[Recruiting presentation](docs/RECRUITING.md)、
[核心基础设施学习指南](docs/LEARNING_GUIDE.zh-CN.md)和
[核心函数逐行导读](docs/CORE_WALKTHROUGH.zh-CN.md)。
