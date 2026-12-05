-- rule: retry_loop | same tool + same key_arg fails again within 10 calls of a previous failure
-- Repeated *successful* calls on one target (several Edits to a file, chunked Reads, polling)
-- are normal work, so only repeated failures count. A plain
-- "3 consecutive same-target calls" rule mostly flags routine multi-Edits.
WITH e AS (
    SELECT sid, seq, turn_seq, tool_name, key_arg, error_text,
           lag(seq) OVER w AS prev_seq, lag(turn_seq) OVER w AS prev_turn
    FROM tool_calls
    WHERE is_error AND key_arg IS NOT NULL
    WINDOW w AS (PARTITION BY sid, tool_name, key_arg ORDER BY seq)
)
SELECT sid, prev_turn AS turn_from, turn_seq AS turn_to, 3 AS severity,
       json_object('tool', tool_name, 'key_arg', key_arg, 'gap_calls', seq - prev_seq,
                   'error', left(error_text, 300))::VARCHAR AS evidence
FROM e
WHERE prev_seq IS NOT NULL AND seq - prev_seq <= 10
