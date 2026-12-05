-- 0002_bm25_maintenance.sql
-- rebuild_bm25_stats()：全量重算 child_chunks.doc_len、bm25_term_stats、bm25_corpus_stats。
-- 与 0001 的触发器语义保持一致：
--   * 先剔除 tsv 中的纯空白词项（正则与 child_chunks_bi 相同，任务 1.4 / 3.1 结论）；
--   * doc_len = 词项位置数之和（无位置信息的词项按 1 计）；
--   * df = 含该词项的子块数；n_docs = 子块数；total_len = doc_len 之和。
-- 单事务内完成（函数体即一个事务），可重复执行（幂等）。
-- 重算期间以 SHARE ROW EXCLUSIVE 锁住 child_chunks，阻止并发写入使统计与数据错位（读不受影响）。
-- 注意：UPDATE child_chunks 不会触发 0001 中的 INSERT / DELETE 触发器。
CREATE OR REPLACE FUNCTION rebuild_bm25_stats() RETURNS void LANGUAGE plpgsql AS $$
BEGIN
  LOCK TABLE child_chunks IN SHARE ROW EXCLUSIVE MODE;

  -- 1) 剔除 tsv 中的纯空白词项（仅更新含此类词项的行）
  UPDATE child_chunks c
     SET tsv = ts_delete(c.tsv,
                         ARRAY(SELECT u.lexeme FROM unnest(c.tsv) AS u
                               WHERE u.lexeme ~ '^[\s\u00a0\u3000]+$'))
   WHERE EXISTS (SELECT 1 FROM unnest(c.tsv) AS u
                 WHERE u.lexeme ~ '^[\s\u00a0\u3000]+$');

  -- 2) 重算 doc_len（仅更新与期望值不一致的行）
  UPDATE child_chunks c
     SET doc_len = x.len
    FROM (SELECT cc.id,
                 COALESCE((SELECT sum(COALESCE(cardinality(u.positions), 1))
                           FROM unnest(cc.tsv) AS u), 0)::integer AS len
            FROM child_chunks cc) x
   WHERE x.id = c.id AND c.doc_len IS DISTINCT FROM x.len;

  -- 3) 重算词项文档频率
  DELETE FROM bm25_term_stats;
  INSERT INTO bm25_term_stats (term, df)
    SELECT u.lexeme, count(*)::integer
      FROM child_chunks c, unnest(c.tsv) AS u
     GROUP BY u.lexeme;

  -- 4) 重算语料统计（单行表，缺失时补建）
  INSERT INTO bm25_corpus_stats (id, n_docs, total_len)
    SELECT 1, count(*), COALESCE(sum(doc_len), 0) FROM child_chunks
  ON CONFLICT (id) DO UPDATE
    SET n_docs = EXCLUDED.n_docs, total_len = EXCLUDED.total_len;
END $$;
