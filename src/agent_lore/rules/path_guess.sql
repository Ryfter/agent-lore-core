-- rule: path_guess | read/edit failed not-found, then a search/shell within 3 calls
SELECT a.sid, a.turn_seq, b.turn_seq, 2,
       json_object('failed_path', a.key_arg, 'then', b.tool_name, 'error', left(a.error_text, 200))::VARCHAR
FROM tool_calls a JOIN tool_calls b ON a.sid = b.sid AND b.seq BETWEEN a.seq + 1 AND a.seq + 3
WHERE a.is_error AND a.tool_class IN ('read', 'edit') AND b.tool_class IN ('search', 'shell')
  AND regexp_matches(lower(a.error_text), 'not exist|no such file|not found|enoent|cannot find')
QUALIFY row_number() OVER (PARTITION BY a.sid, a.seq ORDER BY b.seq) = 1
