# Scoped Memory 基础设施学习指南

这份指南不是 API 使用说明，而是你应该亲自掌握的工程原理。建议按照顺序阅读代码、
运行测试、修改一个参数并观察结果，不要只背结论。

## 1. 先建立领域模型

从 `models.py` 开始。区分四种对象：

- `ConversationSession`：可信会话边界，拥有 owner、game 和 participants。
- `ConversationEvent`：一次不可变的对话事件。
- `MemoryCandidate`：模型抽取后、尚未持久化的事实。
- `StoredMemory`：拥有稳定 ID、时间、过期策略和向量的数据库记录。

记忆 Key 是：

```text
(user_id, scope, slot, game_id, teammate_id)
```

`value` 不属于 Key，因为 value 是会变化的当前状态。如果用户从 sniper 改成 support，
正确行为是更新同一个 `preferred_role`，不是保留两个互相冲突的“当前偏好”。

练习：运行 `tests/test_in_memory_repository.py`，然后把 `value` 错误地加入 Key，观察
upsert 测试为什么失败。

## 2. 理解每张表和外键

打开 PostgreSQL migration：

```text
schema_migrations
memories
conversation_sessions
conversation_events
```

`conversation_events(owner_user_id, session_id)` 外键指向 session 的复合主键。
这同时保证两件事：事件不能指向不存在的会话；删除会话时事件通过 cascade 删除。

`memories.source_event_ids` 没有外键，因为批量导入的记忆可能没有托管会话，而且记忆
可能需要比原始 transcript 保存更久。这里选择的是“证据可追踪”，不是“证据强依赖”。

你应能解释为什么可空的 `game_id/teammate_id` 在数据库里规范化为 `''/0`：普通唯一
约束会把多个 NULL 视为互不相同，导致 global scope 的同一 slot 被重复插入。

练习：在临时 PostgreSQL 中执行 `\d memories`、`\d conversation_events`，手动画出
主键、唯一约束和外键。

## 3. 掌握最重要的 SQL

### Slot upsert

```sql
INSERT INTO memories (...) VALUES (...)
ON CONFLICT (user_id, scope, slot, game_id, teammate_id)
DO UPDATE SET value = excluded.value, ...;
```

冲突目标决定“什么算同一条记忆”。更新列表决定哪些历史属性保留；代码不更新
`memory_id` 和 `created_at`，所以外部引用稳定。

### 安全向量检索

概念顺序必须是：

```sql
SELECT ...
FROM memories
WHERE user_id = :authenticated_user
  AND not_expired
  AND scope_is_compatible
  AND embedding_model = :current_model
ORDER BY embedding <=> :query_vector
LIMIT :semantic_top_n;
```

`WHERE` 是授权边界，`ORDER BY` 只是相关性。绝不能先从所有用户做全局 Top-N，再在
应用层过滤；相关用户的候选可能已经被其他租户挤出，而且向量服务或 reranker 已经
看到了不该看到的数据。

### 事务性 finalize

事务先用 `SELECT ... FOR UPDATE` 锁定 session，再比较当前事件 ID 与抽取时快照。
如果通话在模型抽取期间又写入新事件，就回滚并要求重试。只有快照一致时，所有 memory
upsert 与 session `active → finalized` 才在同一事务提交。

练习：阅读 `test_sqlite_atomic_finalization_rejects_changed_event_snapshot`，把事件快照
检查删掉，描述会发生什么竞态。

## 4. 手算 cosine similarity

两个向量：

```text
a = (1, 0)
b = (1, 1)
dot(a,b) = 1
||a|| = 1
||b|| = sqrt(2)
cos(a,b) = 1 / sqrt(2) ≈ 0.707
normalized = (0.707 + 1) / 2 ≈ 0.854
```

余弦只比较方向，不比较长度。零向量没有方向，代码将其安全地记为 0 原始相似度。
pgvector 的 `<=>` 返回 cosine distance：`distance = 1 - cosine`，因此需要转换才能与
Python 分数一致。

练习：运行 `tests/test_scope_filter.py`，打印每个 hit 的 embedding、rerank 和 combined
分数，确认排序不是只看 cosine。

## 5. 理解 scope 如何阻止泄漏

四种 scope 的合法条件是：

| Scope | 必要上下文 |
|---|---|
| `user_global` | user 相同 |
| `user_game` | user 相同且 game 相同 |
| `teammate_global` | user 相同且 teammate 在当前队伍 |
| `teammate_game` | user、game、teammate 全部相同 |

令牌的 `sub` 是权威 user ID。客户端请求中的 user ID 只能与它一致，不能覆盖它。
写入时同理：DeepSeek 没有权力返回可信 ID，服务端根据 session 和证据事件解析。

科学评测中的 vector-only 基线产生了 0.96 forbidden-hit rate；加入硬过滤后变成 0。
这说明 scope 不是“提高一点准确率”的 feature，而是多租户安全控制。

## 6. 手算时间衰减

公式：

```text
score = exp(-ln(2) × age_days / half_life_days)
```

半衰期 30 天时：0 天为 1，30 天为 0.5，60 天为 0.25，90 天为 0.125。

注意“过期”和“衰减”不同：过期是硬过滤，过期后完全不能返回；衰减只是排序特征，
旧但仍有效的记忆仍可能被检索。

练习：把 half-life 从 30 改成 7，运行 scientific benchmark，观察旧记忆排序变化；
不要立即提交这个修改，因为参数必须由真实数据决定。

## 7. 跟踪 async 异常传播

典型调用链：

```text
FastAPI endpoint
  await SessionMemoryService.prepare_session
    await DeepSeekMemoryExtractor.extract
    await EmbeddingProvider.embed
  await asyncio.to_thread(repository.commit_session_finalization)
```

`await` 不会吞异常。下层 `APIError` 沿协程栈向上传播，在 endpoint 转成 502；领域
`ValueError` 由全局 handler 转成 422；快照冲突明确转成 409。`asyncio.to_thread`
中的异常也会在 await 时重新抛回事件循环。

只允许 reranker 降级，因为它是读取排序增强；抽取失败不能静默写入猜测结果。
格式不合法时，extractor 会进行一次严格修复重试，第二次仍失败就终止写入。

练习：让 fake embedder 返回错误数量，沿着测试 traceback 写出每一层接收到的异常。

## 8. 记忆怎样插入、更新、过期和删除

- 插入：新 Key 创建 UUID，`created_at == updated_at`。
- 更新：同 Key 保留 UUID/created_at，替换 value/content/evidence/vector，推进 updated_at。
- 衰减：根据 updated_at 连续降低排名。
- 过期：`expires_at <= now` 后被硬过滤。
- 修正：生命周期服务重新规范化并重新生成 embedding。
- 删除记忆：只删选定事实。
- 删除用户数据：同一事务删除 memories 和 sessions，events 经外键 cascade 删除。

## 9. 你完成学习的判断标准

不要以“看完代码”为标准。你应该能在不看文档时完成：

1. 画出三张业务表、所有主键和外键。
2. 手写 slot upsert 与安全向量检索 SQL。
3. 手算一个 cosine 和 30/60 天 recency 分数。
4. 给出一个跨用户泄漏例子，并指出是哪条硬过滤阻止它。
5. 描述 finalize 在模型超时、格式错误、事件并发写入和数据库失败时分别发生什么。
6. 用 SDK 跑完 create → turn → event → finalize → retrieve → delete。
7. 解释 scientific benchmark 每个指标的分母，而不是只报最终数字。

做到这些后，你掌握的就是 AI 应用下方真正可迁移的软件基础设施能力：数据模型、
事务、隔离、异步 I/O、可靠性、评测和可运维性。
