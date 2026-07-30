# 核心函数逐行导读

这份导读按当前 `v0.5.0` 源码行号讲解。阅读时把编辑器分成两栏：左边源码，右边本文；
每读完一节就运行文末对应测试。重点不是记住语法，而是能说清每一行保护了什么不变量。

## 1. `SessionMemoryService.prepare_session`：从不可信模型输出到可提交数据

源码：`src/scoped_memory/service.py:106`

| 行 | 代码职责 | 为什么存在 |
|---|---|---|
| 106–113 | 定义 async 函数及 `session/events/now/expires_at` 输入 | `now` 由调用方注入，使时间测试确定；prepare 阶段不写数据库 |
| 114 | 声明“模型工作与持久化分离” | LLM/embedding 网络等待不能占用数据库事务和行锁 |
| 116 | 判断是否为旧版调用方式 | 保留向后兼容，同时让新接口使用可信 `ConversationSession` |
| 117–122 | 固化事件为 tuple，建立 `trusted_session` | 后续 await 期间调用方不能修改这份输入快照 |
| 123–124 | 拒绝已经过期的写入 | 防止刚写入就不可见以及错误时钟数据 |
| 125 | 校验事件都属于 session、说话人可解析、时间合法 | 模型之前先守住身份和会话边界 |
| 127–131 | await extractor | 网络异常和格式异常会自然向上抛；这里不会写入半成品 |
| 132–136 | 先执行 durability policy，再验证可信上下文 | 模型选择 scope，但无权伪造 owner/game/teammate ID |
| 137–139 | 规范化 slot/value | 把 `Preferred Role`、`preferred_role` 等映射到同一稳定 key |
| 140 | 会话内去重 | 同一次抽取产生相同 key 时只保留一个候选 |
| 142–146 | 处理无 embedder 或无候选 | 空结果不发无意义网络请求，并显式记录无 embedding model |
| 147–149 | 一次批量生成向量 | 避免逐条请求造成 N 倍网络往返 |
| 150–151 | 校验输出数量 | provider 返回不完整批次时必须失败，不能错位绑定向量 |
| 152 | 保存实际模型名 | 检索只比较同模型向量，避免不同向量空间混算 |
| 154–162 | 将候选、TTL、向量组合成不可变 `PreparedMemory` | 这是数据库事务可安全消费的完整写入计划 |
| 163–167 | 返回抽取数、入选数和写入计划 | 两个计数让你区分“模型没抽到”和“策略拒绝了” |

关键不变量：函数返回时，所有昂贵且可能失败的模型工作已经结束，但数据库还没有任何
变化。

## 2. `PostgresMemoryRepository._upsert`：插入和冲突更新

源码：`src/scoped_memory/storage/postgres.py:152`

| 行 | 代码职责 | 为什么存在 |
|---|---|---|
| 152–154 | 接收已有 connection | 允许单条写入，也允许多个 upsert 共用 finalize 事务 |
| 155 | 校验向量维度 | pgvector 是固定维度；提前给出可理解错误 |
| 156 | `candidate.to_key()` | 生成 `(user, scope, slot, game, teammate)` 业务身份 |
| 157 | 生成安全 vector literal | 拒绝 NaN/Inf，避免污染索引和分数 |
| 158–167 | 参数化 `INSERT` | 参数不拼进 SQL，避免注入；新 key 获得 UUID 和创建时间 |
| 168 | 指定唯一冲突目标 | 这一行定义“什么算同一条记忆” |
| 169–177 | 更新可变化字段 | value、证据、质量、TTL、向量会更新；ID/created_at 保持稳定 |
| 178 | 返回实际 memory ID | 冲突更新时 PostgreSQL 返回旧记录的稳定 ID |
| 180–186 | 绑定参数并把空 game/teammate 规范化为 `''/0` | PostgreSQL 唯一约束允许多个 NULL；哨兵值阻止 global slot 重复 |
| 187–188 | 重新读取完整记录 | repository 返回统一领域对象，而不是裸数据库行 |

关键不变量：同一业务 key 永远最多一行；“偏好改变”是更新，不是积累相互冲突的当前值。

## 3. `commit_session_finalization`：用事务封闭并发窗口

源码：`src/scoped_memory/storage/postgres.py:391`

| 行 | 代码职责 | 为什么存在 |
|---|---|---|
| 395 | 开启连接与事务 | 任意异常都会让 memories 和 session 状态一起回滚 |
| 396–400 | `SELECT ... FOR UPDATE` | 串行化同一 session 的 finalize/append 冲突 |
| 401–402 | session 不存在即失败 | 禁止产生无来源的托管记忆 |
| 403–410 | finalized 时返回既有结果 | 重试是幂等的，不会重复抽取结果或生成新 ID |
| 411–413 | 事务内重新读取事件 ID | 得到锁保护下的真实快照 |
| 414–415 | 与模型开始前的快照比较 | 如果抽取期间新增对话，拒绝提交过时结论并要求重试 |
| 416–422 | 在同一事务 upsert 全部 prepared memories | 不会出现只写入一半事实的状态 |
| 423–432 | session 原子转为 finalized 并记录 memory IDs | 状态与结果一起成为事实 |
| 433–434 | 返回最终 session、memories、是否幂等重放 | API 可向调用方准确报告结果 |

关键不变量：成功时“全部记忆 + finalized 状态”同时可见；失败时二者都不可见。

## 4. `semantic_search`：scope 是 SQL 授权边界

源码：`src/scoped_memory/storage/postgres.py:436`

| 行 | 代码职责 | 为什么存在 |
|---|---|---|
| 440–443 | 校验查询向量并处理空向量 | 维度错误不进入数据库，空向量不伪造相似结果 |
| 444–451 | 构造硬过滤条件 | user、过期、game、teammate 在向量排序之前过滤 |
| 445 | `user_id=%s` | 最重要的租户隔离条件 |
| 445 | `expires_at IS NULL OR expires_at > %s` | 过期是硬删除语义，不只是降低分数 |
| 446–447 | user-global / user-game 分支 | game 记忆只有在请求带相同 game 时可见 |
| 448–450 | teammate-global / teammate-game 分支 | 只允许当前请求显式列出的 teammate |
| 453–457 | 参数化 game 和 teammate 数组 | 不把动态身份值拼进 SQL |
| 459–461 | 统计所有合法候选 | 用于可观测性，与向量模型可用候选数区分 |
| 462–469 | 在合法集合内按 `<=>` 排序并 LIMIT | HNSW cosine 索引只看授权后的候选；模型名也必须一致 |
| 464 | `(2 - distance) / 2` | pgvector distance=`1-cos`，因此得到 `(1+cos)/2` 的 `[0,1]` 分数 |
| 470–479 | 防御性解析和夹紧分数 | 数据库异常数值不会进入最终排序 |
| 480 | 返回匹配项和 eligible count | 上层不必知道 SQL 细节 |

错误做法是先对全表 `ORDER BY ... LIMIT 50` 再用 Python 过滤。那会让其他用户占满 Top-N，
也意味着未授权文本已经参与向量检索或发送给 reranker。

## 5. `MemoryRetrievalService.retrieve`：完整检索流水线

源码：`src/scoped_memory/retrieval/service.py:58`

| 行 | 代码职责 | 为什么存在 |
|---|---|---|
| 61 | 记录起始时间 | 返回端到端检索延迟 |
| 62–70 | 判断 repository 能否原生向量搜索 | PostgreSQL 用 SQL 硬过滤；SQLite/in-memory 先用同等 ScopeFilter |
| 65–67 | `asyncio.to_thread` 执行同步 repository | 不阻塞 FastAPI 事件循环；线程中的异常会在 await 处重抛 |
| 68 | 在 embedding/rerank 之前过滤 | 未授权内容绝不发送给外部模型 |
| 69–70 | 无合法候选立即返回 | 节省一次 embedding 网络请求 |
| 71–74 | 生成并校验单个 query vector | provider 数量错位是硬失败 |
| 75–90 | PostgreSQL 原生向量路径 | SQL 完成授权过滤、模型过滤、近邻排序和 Top-N |
| 91–109 | 本地 repository 路径 | 补齐缺失文档向量，算 normalized cosine，再截取 Top-N |
| 110–111 | 没有同模型向量时返回空结果 | 不把不可比较的向量混在一起 |
| 113 | 只把已经授权的 semantic 候选变成文档 | 这是外部 reranker 的隐私边界 |
| 114–123 | 调用 reranker；按配置决定抛错或回退 cosine | rerank 是读路径增强，可选择可观测的降级 |
| 125–130 | 逐候选清理模型分数 | NaN/Inf 回退，正常分数夹紧到 `[0,1]` |
| 131–135 | 计算 scope specificity 和时间衰减 | 这两个是解释性业务特征 |
| 136–142 | 加权合成最终分数 | 当前权重是 semantic .65、scope .05、importance .15、confidence .10、recency .05 |
| 143–153 | 应用最低阈值并构造可解释 hit | 每个组成分数都保留给调试与评测 |
| 154–155 | 最终降序并截取 Top-K | `semantic_top_n` 是召回宽度，`top_k` 是返回宽度 |
| 156–164 | 生成安全 prompt context 和元数据 | 调用方能看到候选数、延迟以及 reranker 是否成功 |

## 6. 两个公式必须能手算

源码：`src/scoped_memory/retrieval/scoring.py:17`

余弦相似度：

```text
cos(a,b) = dot(a,b) / (||a|| × ||b||)
normalized_cosine = (cos + 1) / 2
```

`cos` 的范围是 `[-1,1]`，归一化后是 `[0,1]`，才能和 importance/confidence 等特征
相加。零向量没有方向，因此代码返回 0 原始 cosine，而不是除零。

时间衰减：

```text
lambda = ln(2) / half_life_days
recency = exp(-lambda × age_days)
```

半衰期为 30 天时，0/30/60/90 天的分数分别是 1/0.5/0.25/0.125。注意最终权重中
recency 只有 0.05，所以一条记忆从 0 天老化到 30 天，只让总分下降
`0.05 × (1 - 0.5) = 0.025`；它不会压倒明显更相关的语义结果。

## 7. 按顺序运行这些测试

```bash
pytest -q tests/test_service.py
pytest -q tests/test_scope_filter.py
pytest -q tests/test_sqlite_repository.py
pytest -q tests/test_postgres_repository.py
pytest -q tests/test_extraction_security.py
```

每跑完一个测试文件，回答三个问题：它保护哪个不变量；删去哪一行会失败；这个失败在
生产里会表现成数据错误、安全泄漏，还是可用性下降。能独立回答后，你才是真的理解，
而不是“读过代码”。
