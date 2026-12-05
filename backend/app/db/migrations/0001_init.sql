-- 0001_init.sql
-- 依据 design.md「Data Models」。迁移运行器在事务内执行本文件，并在同一事务写入 schema_migrations。
-- 偏离设计之处（均不改变表结构语义）：
--   1) schema_migrations 使用 IF NOT EXISTS：运行器需要先读取已执行版本，会先行创建同定义的表；
--   2) child_chunks_bi 触发器在计算 doc_len 之前先剔除 tsv 中的纯空白词项（任务 1.4 结论：
--      jiebacfg 会把空格 / 换行 / 制表符产出为词项，污染 tsv、doc_len、bm25_term_stats）。
--      AFTER INSERT / DELETE 触发器读取的是剔除后的 NEW.tsv / OLD.tsv，因此 df、doc_len 均基于剔除后的 tsv；
--   3) child_chunks_ad 触发器修正了设计原文的缺陷（见该函数内注释）。
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_jieba;
CREATE EXTENSION IF NOT EXISTS pgcrypto;          -- gen_random_uuid()

CREATE TABLE IF NOT EXISTS schema_migrations (
  version     integer PRIMARY KEY,
  applied_at  timestamptz NOT NULL DEFAULT now()
);

-- 键值配置（API Key 不在此表，存于凭据管理器）
CREATE TABLE settings (
  key         text PRIMARY KEY,
  value       jsonb NOT NULL,
  updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE update_runs (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  kind           text NOT NULL CHECK (kind IN ('initial','daily')),
  trigger        text NOT NULL CHECK (trigger IN ('startup','schedule','manual','rebuild')),
  run_date       date NOT NULL,
  status         text NOT NULL CHECK (status IN ('running','success','partial','failed','interrupted')),
  started_at     timestamptz NOT NULL DEFAULT now(),
  ended_at       timestamptz,
  failure_reason text,
  progress       jsonb NOT NULL DEFAULT '{}'::jsonb
);
-- 同一时刻最多一个执行中的任务
CREATE UNIQUE INDEX uq_update_runs_one_running ON update_runs ((true)) WHERE status = 'running';
-- 每个自然日最多一条成功或部分成功的每日更新
CREATE UNIQUE INDEX uq_update_runs_daily_done ON update_runs (run_date)
  WHERE kind = 'daily' AND status IN ('success','partial');

CREATE TABLE documents (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  source_url    text NOT NULL UNIQUE,                       -- 规范化 URL
  source_site   text NOT NULL,
  title         text,
  author        text,
  published_at  timestamptz,
  crawled_at    timestamptz NOT NULL,
  topic         text NOT NULL CHECK (topic IN ('ai','音视频','java后端','前端')),
  ingest_batch  text NOT NULL CHECK (ingest_batch = '首次构建' OR ingest_batch ~ '^\d{4}-\d{2}-\d{2}$'),
  build_site    text,                                       -- 首次构建的入口站点标识
  run_id        uuid REFERENCES update_runs(id) ON DELETE SET NULL,
  content_hash  char(64) NOT NULL,                          -- 规范化 Markdown 的 SHA-256
  simhash       bit(64) NOT NULL,
  markdown      text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_documents_topic_batch ON documents (topic, ingest_batch);
CREATE INDEX ix_documents_site        ON documents (source_site);
CREATE INDEX ix_documents_hash        ON documents (content_hash);

CREATE TABLE parent_chunks (
  id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id  uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  seq          integer NOT NULL CHECK (seq >= 1),
  content      text NOT NULL,
  UNIQUE (document_id, seq),
  UNIQUE (id, document_id)                                   -- 供子块复合外键使用
);

CREATE TABLE child_chunks (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- 融合时同分按此升序
  parent_id    uuid   NOT NULL,
  document_id  uuid   NOT NULL,
  seq          integer NOT NULL CHECK (seq >= 1),
  content      text   NOT NULL,                                 -- 含前置重叠
  overlap_len  integer NOT NULL DEFAULT 0 CHECK (overlap_len >= 0 AND overlap_len <= char_length(content)),
  code_langs   text[] NOT NULL DEFAULT '{}',
  embedding    vector(1024) NOT NULL,                           -- 每个子块恰好一条
  tsv          tsvector NOT NULL,                               -- jieba 分词 + 标识符词项（由应用写入，非生成列）
  doc_len      integer NOT NULL DEFAULT 0,                      -- 触发器计算：词项位置数之和
  UNIQUE (parent_id, seq),
  FOREIGN KEY (parent_id, document_id)
    REFERENCES parent_chunks (id, document_id) ON DELETE CASCADE
);
-- 稠密检索：HNSW，余弦距离（向量已归一化）
CREATE INDEX ix_child_embedding_hnsw ON child_chunks
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- BM25 候选召回
CREATE INDEX ix_child_tsv_gin ON child_chunks USING gin (tsv);
CREATE INDEX ix_child_document ON child_chunks (document_id);

-- BM25 统计量
CREATE TABLE bm25_term_stats (
  term text PRIMARY KEY,
  df   integer NOT NULL CHECK (df > 0)
);
CREATE TABLE bm25_corpus_stats (
  id        smallint PRIMARY KEY CHECK (id = 1),
  n_docs    bigint NOT NULL DEFAULT 0,
  total_len bigint NOT NULL DEFAULT 0
);
INSERT INTO bm25_corpus_stats (id) VALUES (1);

-- BEFORE INSERT：剔除纯空白词项，再计算 doc_len（词项位置数之和；无位置信息的词项按 1 计）
CREATE FUNCTION child_chunks_bi() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  NEW.tsv := ts_delete(NEW.tsv,
                       ARRAY(SELECT u.lexeme FROM unnest(NEW.tsv) AS u
                             WHERE u.lexeme ~ '^[\s\u00a0\u3000]+$'));
  NEW.doc_len := COALESCE((SELECT sum(COALESCE(cardinality(positions), 1))
                           FROM unnest(NEW.tsv)), 0);
  RETURN NEW;
END $$;
CREATE TRIGGER trg_child_bi BEFORE INSERT ON child_chunks
  FOR EACH ROW EXECUTE FUNCTION child_chunks_bi();

CREATE FUNCTION child_chunks_ai() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO bm25_term_stats (term, df)
    SELECT lexeme, 1 FROM unnest(NEW.tsv)
  ON CONFLICT (term) DO UPDATE SET df = bm25_term_stats.df + 1;
  UPDATE bm25_corpus_stats SET n_docs = n_docs + 1, total_len = total_len + NEW.doc_len WHERE id = 1;
  RETURN NEW;
END $$;
CREATE TRIGGER trg_child_ai AFTER INSERT ON child_chunks
  FOR EACH ROW EXECUTE FUNCTION child_chunks_ai();

CREATE FUNCTION child_chunks_ad() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  -- 设计原文是先 UPDATE df-1 再 DELETE df<=0，但 df 列有 CHECK (df > 0)，df 降到 0 时 UPDATE 本身会违反约束；
  -- 因此改为：df 将降为 0 的词项先删除，其余词项再递减。结果与原意一致。
  DELETE FROM bm25_term_stats s
    USING unnest(OLD.tsv) u WHERE s.term = u.lexeme AND s.df <= 1;
  UPDATE bm25_term_stats s SET df = s.df - 1
    FROM unnest(OLD.tsv) u WHERE s.term = u.lexeme;
  UPDATE bm25_corpus_stats SET n_docs = n_docs - 1, total_len = total_len - OLD.doc_len WHERE id = 1;
  RETURN OLD;
END $$;
CREATE TRIGGER trg_child_ad AFTER DELETE ON child_chunks
  FOR EACH ROW EXECUTE FUNCTION child_chunks_ad();

CREATE TABLE conversations (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  title       text NOT NULL CHECK (char_length(title) BETWEEN 1 AND 50),
  created_at  timestamptz NOT NULL DEFAULT now(),
  updated_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_conversations_updated ON conversations (updated_at DESC);

CREATE TABLE messages (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  seq             bigint GENERATED ALWAYS AS IDENTITY,        -- 稳定排序
  conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role            text NOT NULL CHECK (role IN ('user','assistant')),
  content         text NOT NULL,
  created_at      timestamptz NOT NULL DEFAULT now(),
  reply_to        uuid REFERENCES messages(id) ON DELETE CASCADE,   -- 回复指向的用户消息
  status          text CHECK (status IN ('generating','completed','interrupted','failed')),
  answer_path     text CHECK (answer_path IN ('direct','kb')),
  route_source    text CHECK (route_source IN ('router','forced','fallback')),
  retrieval_status text CHECK (retrieval_status IN ('ok','empty','failed')),
  error_category  text,
  error_message   text
);
CREATE INDEX ix_messages_conv ON messages (conversation_id, seq);

-- 引用快照：不对 documents / parent_chunks 建外键，文档删除或更新后历史回复不变
CREATE TABLE citations (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  message_id      uuid NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  n               integer NOT NULL CHECK (n >= 1),
  parent_chunk_id uuid,
  doc_title       text,
  source_site     text NOT NULL,
  source_url      text NOT NULL,
  content         text NOT NULL,
  UNIQUE (message_id, n)
);

CREATE TABLE evaluations (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  message_id      uuid NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
  status          text NOT NULL CHECK (status IN ('running','completed','failed')),
  query_text      text NOT NULL,
  context_text    text NOT NULL DEFAULT '',                    -- 实际提供的全部 Parent_Chunk 文本
  ground_truth    text NOT NULL DEFAULT '',
  correctness numeric(3,2), correctness_reason text,
  groundedness numeric(3,2), groundedness_reason text,
  relevance numeric(3,2), relevance_reason text,
  completeness numeric(3,2), completeness_reason text,
  unsupported_claim numeric(3,2), unsupported_claim_reason text,
  conflict_disclosure numeric(3,2), conflict_disclosure_reason text,
  attempts        jsonb NOT NULL DEFAULT '[]'::jsonb,         -- [{raw, failure_category}]，失败时保留全部原始输出
  completed_at    timestamptz,
  created_at      timestamptz NOT NULL DEFAULT now(),
  CHECK (status <> 'completed' OR (
    correctness BETWEEN 0 AND 1 AND groundedness BETWEEN 0 AND 1 AND relevance BETWEEN 0 AND 1 AND
    completeness BETWEEN 0 AND 1 AND unsupported_claim BETWEEN 0 AND 1 AND conflict_disclosure BETWEEN 0 AND 1 AND
    correctness_reason IS NOT NULL AND groundedness_reason IS NOT NULL AND relevance_reason IS NOT NULL AND
    completeness_reason IS NOT NULL AND unsupported_claim_reason IS NOT NULL AND conflict_disclosure_reason IS NOT NULL))
);
CREATE INDEX ix_evaluations_completed ON evaluations (completed_at) WHERE status = 'completed';

-- 首次构建的持久化队列（断点续传）与每日候选
CREATE TABLE crawl_queue (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id        uuid NOT NULL REFERENCES update_runs(id) ON DELETE CASCADE,
  site_key      text NOT NULL,
  url           text NOT NULL,                                -- 规范化 URL
  depth         integer NOT NULL CHECK (depth >= 0),
  status        text NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending','processing','done','failed','discarded')),
  error         text,
  enqueued_at   timestamptz NOT NULL DEFAULT now(),
  processed_at  timestamptz,
  UNIQUE (run_id, url)                                        -- 同一任务内每个规范化 URL 最多一次
);
CREATE INDEX ix_crawl_queue_pick ON crawl_queue (run_id, site_key, status, depth, id);

CREATE TABLE build_sites (
  run_id         uuid NOT NULL REFERENCES update_runs(id) ON DELETE CASCADE,
  site_key       text NOT NULL,
  entry_url      text NOT NULL,
  status         text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','running','done','build_failed')),
  pages_fetched  integer NOT NULL DEFAULT 0,
  docs_ingested  integer NOT NULL DEFAULT 0,
  child_chunks   integer NOT NULL DEFAULT 0,
  failed_count   integer NOT NULL DEFAULT 0,
  failure_reason text,
  PRIMARY KEY (run_id, site_key)
);

-- 首次构建完成记录（存在即视为已完成）
CREATE TABLE build_completion (
  id           smallint PRIMARY KEY CHECK (id = 1),
  run_id       uuid NOT NULL REFERENCES update_runs(id),
  completed_at timestamptz NOT NULL
);

-- 12 类丢弃，每个页面在一次运行内只计入一类
CREATE TABLE discard_records (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  run_id     uuid NOT NULL REFERENCES update_runs(id) ON DELETE CASCADE,
  run_date   date NOT NULL,
  url        text NOT NULL,
  category   text NOT NULL CHECK (category IN (
    '非白名单','非主题','营销广告','引流课程','面试刷题水文','不符合收录类型',
    '重复','超出配额','过滤失败','抓取失败','解析失败','入库失败')),
  reason     text NOT NULL,
  topic      text,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (run_id, url)
);
CREATE INDEX ix_discard_date ON discard_records (run_date);

CREATE TABLE daily_reports (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  kind           text NOT NULL DEFAULT 'daily' CHECK (kind IN ('daily','initial')),
  report_date    date NOT NULL,
  run_id         uuid REFERENCES update_runs(id) ON DELETE SET NULL,
  status         text NOT NULL CHECK (status IN ('success','partial')),
  started_at     timestamptz NOT NULL,
  ended_at       timestamptz NOT NULL,
  content        jsonb NOT NULL,                              -- 见 Report_Generator 结构
  summary_status text NOT NULL DEFAULT 'ok' CHECK (summary_status IN ('ok','failed')),
  viewed_at      timestamptz,                                 -- 为空表示仍需"新日报"提醒
  created_at     timestamptz NOT NULL DEFAULT now()
);
-- 每个自然日最多一份日报，重复生成时 upsert 替换
CREATE UNIQUE INDEX uq_daily_reports_date ON daily_reports (report_date) WHERE kind = 'daily';

CREATE TABLE execution_traces (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  kind        text NOT NULL CHECK (kind IN ('chat','initial','daily','eval')),
  ref_id      uuid NOT NULL,                                  -- message_id 或 run_id
  created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_traces_ref ON execution_traces (ref_id);
CREATE INDEX ix_traces_created ON execution_traces (created_at);   -- 14 天清理

CREATE TABLE trace_steps (
  trace_id     uuid NOT NULL REFERENCES execution_traces(id) ON DELETE CASCADE,
  idx          integer NOT NULL,
  name         text NOT NULL,
  started_at   timestamptz NOT NULL,
  duration_ms  integer NOT NULL CHECK (duration_ms >= 0),
  status       text NOT NULL CHECK (status IN ('success','failed','skipped')),
  error        text,                                          -- 仅 failed 时有值
  detail       jsonb NOT NULL DEFAULT '{}'::jsonb,
  PRIMARY KEY (trace_id, idx),
  CHECK (status = 'failed' OR error IS NULL)
);
