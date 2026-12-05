-- rule: long_session | a session compacted twice or more, or longer than 1,000 turns
-- Flags the second compaction (or the last turn); one flag per session.
WITH c AS (
    SELECT sid, seq, row_number() OVER (PARTITION BY sid ORDER BY seq) AS n
    FROM turns
    WHERE role = 'user' AND regexp_matches(lower(ltrim(left(text, 200))),
          '\A(this session is being continued from a previous conversation|your conversation was summarized)')
), s AS (
    SELECT s.sid, s.n_turns, max(c.n) AS compactions, min(c.seq) FILTER (WHERE c.n = 2) AS second_at
    FROM sessions s LEFT JOIN c USING (sid)
    GROUP BY s.sid, s.n_turns
)
SELECT sid, coalesce(second_at, n_turns - 1), coalesce(second_at, n_turns - 1), 1,
       json_object('turns', n_turns, 'compactions', coalesce(compactions, 0))::VARCHAR
FROM s
WHERE coalesce(compactions, 0) >= 2 OR n_turns > 1000
