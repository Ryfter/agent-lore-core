-- rule: token_hog | an assistant turn whose output tokens are in its agent's top 1% (min 4,000)
-- Only agents that record per-turn tokens (Claude Code, Codex) can fire. Tool results are stored trimmed,
-- so their size can't be measured here.
WITH t AS (
    SELECT t.sid, t.seq, t.tokens_out, s.agent,
           quantile_cont(t.tokens_out, 0.99) OVER (PARTITION BY s.agent) AS p99
    FROM turns t JOIN sessions s USING (sid)
    WHERE t.role = 'assistant' AND t.tokens_out IS NOT NULL
)
SELECT sid, seq, seq, 1, json_object('tokens_out', tokens_out, 'agent_p99', round(p99))::VARCHAR
FROM t
WHERE tokens_out >= greatest(p99, 4000)
