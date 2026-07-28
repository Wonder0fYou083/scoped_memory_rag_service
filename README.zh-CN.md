# Scoped Memory RAG

[English](README.md) | 简体中文

一个可部署的对话与语音智能体长期记忆服务。系统在会话结束后使用
DeepSeek 提取持久事实，依据可信元数据限定用户、游戏和队友作用域，
再通过千问向量与重排序模型，为后续智能体对话检索安全、相关的记忆上下文。

## 系统架构

### 写入流程

1. 语音后端提交可信的 `ConversationSession` 及其事件列表。
2. `deepseek-v4-flash` 只生成语义字段，不能提供任何可信标识符。
3. 服务验证证据，并从会话元数据中解析用户、游戏和队友 ID。
4. 置信度与重要性策略过滤低质量或短期事实。
5. 确定性的别名规则统一记忆槽位和值。
6. `text-embedding-v4` 为通过筛选的记忆生成向量。
7. SQLite 按
   `(user_id, scope, slot, game_id, teammate_id)` 执行槽位级 upsert；
   更新已有记忆时保留原始 `memory_id` 和 `created_at`。

### 读取流程

1. 硬过滤确保用户身份与令牌绑定，并检查过期时间、游戏和队友上下文。
2. 余弦相似度选出语义 Top-N 候选。
3. `qwen3-rerank` 只对已经通过硬过滤的候选重新排序。
4. 最终分数综合语义相关性、作用域具体性、重要性、置信度和指数衰减的新近度：

   `S = 0.50·semantic + 0.15·scope + 0.15·importance + 0.10·confidence + 0.10·recency`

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
```

使用 Docker 启动：

```bash
docker compose up --build -d
curl http://localhost:8080/health/ready
```

数据库保存在 `scoped-memory-data` Docker 数据卷中。生产环境应在 8080 端口前
部署 TLS 反向代理或私有服务网格。

也可以在本地安装：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
scoped-memory-api serve
```

CLI 会自动加载项目根目录的 `.env`。OpenAPI 文档位于 `/docs`。

## 语音智能体接入流程

主密钥只能保存在可信的语音后端中。针对每个终端用户签发一个短期访问令牌：

```bash
curl http://localhost:8080/v1/auth/token \
  -H "Authorization: Bearer $SCOPED_MEMORY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id":105,"ttl_seconds":900}'
```

之后使用返回的 `access_token` 代表该用户调用服务。令牌中的 `sub` 声明是权威
用户 ID；客户端无法通过修改 JSON 字段读取其他用户的记忆。

会话结束时：

```bash
curl http://localhost:8080/v1/sessions/finalize \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "session": {
      "session_id": "call-123",
      "started_at": "2026-07-27T10:00:00+00:00",
      "game_id": "cod",
      "participants": [
        {"speaker_ref":"bill","user_id":250,"display_name":"Bill"}
      ]
    },
    "events": [
      {
        "event_id":"event-1",
        "session_id":"call-123",
        "speaker":"user",
        "content":"I prefer playing sniper with Bill.",
        "created_at":"2026-07-27T10:01:00+00:00"
      }
    ]
  }'
```

智能体生成回复之前：

```bash
curl http://localhost:8080/v1/memories/retrieve \
  -H "Authorization: Bearer $USER_ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "text":"Which role should I suggest?",
    "game_id":"cod",
    "teammate_ids":[250],
    "semantic_top_n":20,
    "top_k":5,
    "min_score":0.35
  }'
```

将返回的 `context` 字符串注入语音智能体受保护的提示词中。如果 `context` 为空，
表示记忆服务主动放弃召回，智能体应在没有长期记忆的情况下继续回答。

## API 列表

| 方法 | 路径 | 权限／用途 |
|---|---|---|
| `POST` | `/v1/auth/token` | 主密钥；签发用户令牌 |
| `POST` | `/v1/sessions/finalize` | `memory:write`；提取并 upsert 记忆 |
| `POST` | `/v1/memories/retrieve` | `memory:read`；检索提示词上下文 |
| `GET` | `/v1/memories` | `memory:read`；列出用户记忆 |
| `GET` | `/v1/memories/export` | `memory:read`；导出用户数据 |
| `PATCH` | `/v1/memories/{id}` | `memory:write`；修正记忆或修改过期时间 |
| `DELETE` | `/v1/memories/{id}` | `memory:delete`；删除单条记忆 |
| `DELETE` | `/v1/memories` | `memory:delete`；确认后删除全部记忆 |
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

## 运维操作

无需停止 API 即可创建事务一致的数据库备份：

```bash
scoped-memory-api backup --output backups/memory-$(date +%F).sqlite3
```

本地诊断时可以通过 CLI 签发令牌：

```bash
scoped-memory-api issue-token --user-id 105 --scope memory:read
```

SQLite 通过 `PRAGMA user_version` 管理架构版本。如果数据库版本高于当前代码支持的
版本，服务会拒绝启动。请求日志采用 JSON 格式，并包含请求 ID、状态码和延迟。
`/metrics` 暴露请求计数、延迟总和以及重排序降级次数。默认情况下，每个已认证主体
每分钟最多请求 600 次。

## 配置项

| 环境变量 | 默认值 | 用途 |
|---|---|---|
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` | 记忆提取模型 |
| `DASHSCOPE_EMBEDDING_MODEL` | `text-embedding-v4` | 稠密向量模型 |
| `DASHSCOPE_RERANK_MODEL` | `qwen3-rerank` | 千问文本重排序模型 |
| `DASHSCOPE_BASE_URL` | 北京共享地址 | 向量与重排序 API 地址 |
| `SCOPED_MEMORY_API_KEY` | 必填 | 后端主密钥 |
| `SCOPED_MEMORY_JWT_SECRET` | 必填 | HS256 签名密钥，至少 32 个字符 |
| `SCOPED_MEMORY_JWT_ISSUER` | `scoped-memory-rag` | 必须匹配的令牌签发者 |
| `SCOPED_MEMORY_JWT_AUDIENCE` | `voice-agent` | 必须匹配的令牌受众 |
| `SCOPED_MEMORY_REQUESTS_PER_MINUTE` | `600` | 每个身份每分钟请求上限 |
| `SCOPED_MEMORY_DATABASE` | `data/scoped_memory.sqlite3` | SQLite 文件路径 |
| `SCOPED_MEMORY_HALF_LIFE_DAYS` | `30` | 新近度半衰期 |
| `SCOPED_MEMORY_ALLOW_RERANK_FALLBACK` | `true` | 千问重排序失败时回退到余弦相似度 |
| `SCOPED_MEMORY_OFFLINE` | `false` | 开发时使用本地检索提供器 |

## 验证与测试

```bash
pytest -q
python benchmark/run_benchmark.py --users 100
python benchmark/run_eval.py --live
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

SQLite 适用于单个 API 副本。如果需要水平扩展，可基于现有 `MemoryRepository`
协议接入 PostgreSQL/pgvector，并使用 Redis 作为共享限流器；提取与检索编排层
无需修改。
