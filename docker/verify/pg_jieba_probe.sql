-- docker/verify/pg_jieba_probe.sql
-- 风险 R2 行为探测：pg_jieba 对中文词语与英文技术标识符的分词行为，以及 hnsw 索引可建性。
-- 运行方式（在 idol0 仓库根目录）：
--   docker exec -i idol0-db psql -U idol0 -d idol0 -f - < docker/verify/pg_jieba_probe.sql > docker/verify/probe_results.txt 2>&1
-- 本脚本只创建会话级临时对象（TEMP 表），结束时显式清理，不留持久对象。

\set ON_ERROR_STOP off
\pset pager off
\pset null '(null)'

\echo ==== 0. 环境 ====
SELECT version() AS pg_version;
SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_jieba') ORDER BY extname;
SELECT cfgname FROM pg_ts_config WHERE cfgname LIKE 'jieba%' ORDER BY cfgname;

\echo
\echo ==== 1. 中文词语分词（jiebacfg）====
SELECT to_tsvector('jiebacfg', '我们使用向量数据库做知识库检索') AS tsv_zh_1;
SELECT to_tsvector('jiebacfg', '组件通信与状态管理') AS tsv_zh_2;
SELECT to_tsvector('jiebacfg', '大语言模型的检索增强生成') AS tsv_zh_3;

\echo
\echo ==== 2. 英文技术标识符：整词保留 / 是否被拆分 ====
-- 2.1 驼峰标识符
SELECT 'defineProps' AS input, to_tsvector('jiebacfg', 'defineProps') AS tsv;
SELECT 'ipcRenderer' AS input, to_tsvector('jiebacfg', 'ipcRenderer') AS tsv;
-- 2.2 带连字符
SELECT 'v-model' AS input, to_tsvector('jiebacfg', 'v-model') AS tsv;
-- 2.3 带点
SELECT 'a.b.c' AS input, to_tsvector('jiebacfg', 'a.b.c') AS tsv;
-- 2.4 带上下文的句子
SELECT to_tsvector('jiebacfg', '在组件中使用 v-model 绑定，并通过 defineProps 声明属性，主进程用 ipcRenderer 通信，引用 a.b.c 路径') AS tsv_sentence;

\echo
\echo ==== 3. 大小写：是否统一小写 ====
SELECT to_tsvector('jiebacfg', 'DefineProps IPCRENDERER BrowserWindow LangGraph V-MODEL') AS tsv_mixed_case;
-- 若结果中无任何含大写字母的词项，则为 true
SELECT NOT EXISTS (
  SELECT 1
  FROM unnest(tsvector_to_array(
         to_tsvector('jiebacfg', 'DefineProps IPCRENDERER BrowserWindow LangGraph V-MODEL Hello World'))) AS lexeme
  WHERE lexeme <> lower(lexeme)
) AS all_lexemes_lowercase;

\echo
\echo ==== 4. 词元类型明细（ts_debug，辅助判断拆分来源）====
SELECT alias, token, lexemes FROM ts_debug('jiebacfg', 'v-model defineProps ipcRenderer a.b.c');

\echo
\echo ==== 5. jieba_user.dict 是否生效 ====
-- 字典内含 v-model / v-if / defineProps / ipcRenderer / LangGraph 等。
-- 若用户词典生效，连字符词应整体成词；若被拆分，则说明词典对该类词无效。
SELECT 'v-if'          AS input, to_tsvector('jiebacfg', 'v-if')          AS tsv;
SELECT 'v-for'         AS input, to_tsvector('jiebacfg', 'v-for')         AS tsv;
SELECT 'v-bind'        AS input, to_tsvector('jiebacfg', 'v-bind')        AS tsv;
SELECT 'v-slot'        AS input, to_tsvector('jiebacfg', 'v-slot')        AS tsv;
SELECT 'contextBridge' AS input, to_tsvector('jiebacfg', 'contextBridge') AS tsv;
SELECT 'LangGraph'     AS input, to_tsvector('jiebacfg', 'LangGraph')     AS tsv;
SELECT 'ipcMain'       AS input, to_tsvector('jiebacfg', 'ipcMain')       AS tsv;
-- 词典外的对照：未登录的带连字符词
SELECT 'v-foo-bar (词典外)' AS input, to_tsvector('jiebacfg', 'v-foo-bar') AS tsv;
SELECT 'my-component (词典外)' AS input, to_tsvector('jiebacfg', 'my-component') AS tsv;
-- 中文语境中的词典词
SELECT to_tsvector('jiebacfg', '使用v-model实现双向绑定') AS tsv_dict_in_zh;
SELECT to_tsvector('jiebacfg', '使用 v-model 实现双向绑定') AS tsv_dict_in_zh_spaced;

\echo
\echo ==== 6. 查询侧：to_tsquery / plainto_tsquery 行为 ====
SELECT plainto_tsquery('jiebacfg', 'v-model') AS plainto_vmodel;
SELECT plainto_tsquery('jiebacfg', 'defineProps') AS plainto_defineprops;
-- 设计采用的精确词项 tsquery 字面量形式（应用侧转义拼接）
SELECT to_tsquery('simple', $$'v-model' | 'defineprops'$$) AS tsquery_literal_simple;
SELECT to_tsvector('jiebacfg', '组件') @@ to_tsquery('simple', $$'组件'$$) AS zh_term_match;

\echo
\echo ==== 7. 应用侧标识符词项方案可行性（tsvector 字面量拼接）====
-- 设计：to_tsvector('jiebacfg', content) || '<标识符 tsvector 字面量>'::tsvector
SELECT (to_tsvector('jiebacfg', '在组件中使用 绑定') || $$'v-model':3,17 'a.b.c':9$$::tsvector) AS tsv_combined;
SELECT (to_tsvector('jiebacfg', '在组件中使用 绑定') || $$'v-model':3,17 'a.b.c':9$$::tsvector)
       @@ to_tsquery('simple', $$'v-model'$$) AS hyphen_term_match;
SELECT (to_tsvector('jiebacfg', '在组件中使用 绑定') || $$'v-model':3,17 'a.b.c':9$$::tsvector)
       @@ to_tsquery('simple', $$'a.b.c'$$) AS dot_term_match;
-- 词项位置数（BM25 的 tf / doc_len 依赖）
SELECT lexeme, cardinality(positions) AS tf
FROM unnest(to_tsvector('jiebacfg', '在组件中使用 绑定') || $$'v-model':3,17 'a.b.c':9$$::tsvector);

\echo
\echo ==== 7b. 查询侧：用 ::tsquery 直接转换（不经过解析器，设计 SQL 中 $5::tsquery 的实际形态）====
SELECT $$'v-model' | 'defineprops' | '组件'$$::tsquery AS tsquery_cast;
SELECT (to_tsvector('jiebacfg', '在组件中使用 绑定') || $$'v-model':3,17 'a.b.c':9$$::tsvector)
       @@ $$'v-model'$$::tsquery AS hyphen_term_match_cast;
SELECT (to_tsvector('jiebacfg', '在组件中使用 绑定') || $$'v-model':3,17 'a.b.c':9$$::tsvector)
       @@ $$'a.b.c' | '不存在'$$::tsquery AS dot_term_match_cast;
-- 词典外带连字符标识符：jieba 自身会拆分，必须由应用侧词项承担
SELECT (to_tsvector('jiebacfg', '使用 my-component 与 v-foo-bar')
        || $$'my-component':3 'v-foo-bar':5$$::tsvector) @@ $$'my-component' & 'v-foo-bar'$$::tsquery AS oov_hyphen_match_cast;

\echo
\echo ==== 7c. 空白词项污染：jiebacfg 会把空白产出为词项，以及用 ts_delete 剔除 ====
SELECT to_tsvector('jiebacfg', E'第一行\n第二行\t第三行  末尾，标点。') AS tsv_whitespace;
SELECT ts_delete(to_tsvector('jiebacfg', '组件 通信 状态 管理'), ARRAY[' ']) AS tsv_after_ts_delete;
SELECT lexeme, cardinality(positions) AS tf
FROM unnest(ts_delete(to_tsvector('jiebacfg', '组件 通信 组件 管理'), ARRAY[' ']));
-- 通用剔除：删除所有纯空白词项（含 \n、\t、多空格组成的词项）
WITH t AS (SELECT to_tsvector('jiebacfg', E'第一行\n第二行\t第三行  末尾') AS v)
SELECT ts_delete(v, ARRAY(SELECT lexeme FROM unnest(v) WHERE lexeme ~ '^\s+$')) AS tsv_blank_stripped FROM t;
-- 非字母数字、非空白的词项（标点、符号）是否出现
SELECT lexeme FROM unnest(to_tsvector('jiebacfg', '你好，世界！（测试）【方括号】"引号" 100% #tag @user')) AS u(lexeme, positions, weights)
WHERE lexeme !~ '[[:alnum:]]' OR lexeme ~ '^\s+$';

\echo
\echo ==== 7d. 应用侧剔除标识符后再送入 jieba：剔除标识符的文本分词结果 ====
SELECT to_tsvector('jiebacfg', '在组件中使用    绑定，引用  路径') AS tsv_after_strip_identifiers;
-- 大小写：词典区分大小写，大写连字符标识符会被拆分，应用侧必须先提取并转小写
SELECT 'V-Model (大写)' AS input, to_tsvector('jiebacfg', 'V-Model') AS tsv;
SELECT 'v-model (小写)' AS input, to_tsvector('jiebacfg', 'v-model') AS tsv;
-- 下划线标识符（设计假设 jieba 以 eng 词元整词保留，此处验证）
SELECT 'use_state my_var_name MAX_RETRY_COUNT' AS input, to_tsvector('jiebacfg', 'use_state my_var_name MAX_RETRY_COUNT') AS tsv_underscore;
SELECT alias, token, lexemes FROM ts_debug('jiebacfg', 'use_state MAX_RETRY_COUNT');

\echo
\echo ==== 8. hnsw 索引可建性（临时表 + vector(1024)，结束后清理）====
CREATE TEMP TABLE probe_hnsw (id serial PRIMARY KEY, embedding vector(1024) NOT NULL);
INSERT INTO probe_hnsw (embedding)
SELECT (SELECT array_agg(((g * 31 + d * 17) % 101) / 100.0 + 0.01)::real[]::vector(1024)
        FROM generate_series(1, 1024) AS d)
FROM generate_series(1, 200) AS g;
SELECT count(*) AS inserted_rows FROM probe_hnsw;
CREATE INDEX probe_hnsw_idx ON probe_hnsw
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'probe_hnsw' ORDER BY indexname;
SET hnsw.ef_search = 100;
SELECT id, round((1 - (embedding <=> (SELECT embedding FROM probe_hnsw WHERE id = 1)))::numeric, 4) AS sim
FROM probe_hnsw
ORDER BY embedding <=> (SELECT embedding FROM probe_hnsw WHERE id = 1)
LIMIT 3;
RESET hnsw.ef_search;

\echo
\echo ==== 9. 清理 ====
DROP INDEX IF EXISTS probe_hnsw_idx;
DROP TABLE IF EXISTS probe_hnsw;
-- 确认无残留（含 pg_temp 命名空间与普通 schema）
SELECT count(*) AS leftover_probe_tables
FROM pg_class
WHERE relname LIKE 'probe_hnsw%';

\echo
\echo ==== 探测结束 ====
