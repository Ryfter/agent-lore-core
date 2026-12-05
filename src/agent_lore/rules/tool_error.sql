-- rule: tool_error | tool results marked as errors
SELECT sid, turn_seq AS turn_from, turn_seq AS turn_to, 2 AS severity,
       json_object('tool', tool_name, 'key_arg', key_arg, 'error', left(error_text, 300))::VARCHAR AS evidence
FROM tool_calls WHERE is_error
