-- rule: interrupt | the user stopped a turn or rejected a tool call
-- Tool calls the user refused, plus the marker turns agents write when a turn is cut short. Claude Code
-- also writes a "[Request interrupted by user for tool use]" turn after a refused call; the call already counts.
SELECT sid, turn_seq AS turn_from, turn_seq AS turn_to, 2 AS severity,
       json_object('kind', 'rejected_tool', 'tool', tool_name, 'key_arg', key_arg, 'error', left(error_text, 300))::VARCHAR
FROM tool_calls
WHERE is_error
  AND regexp_matches(lower(left(error_text, 400)),
      'doesn''t want to proceed|tool use was rejected|interrupted by user|rejected by (the )?user|user (rejected|denied|declined|cancell?ed)')
  AND NOT regexp_matches(lower(left(error_text, 400)), 'sandbox')
UNION ALL
SELECT sid, seq, seq, 2,
       json_object('kind', 'interrupted_turn', 'role', role, 'text', left(text, 200))::VARCHAR
FROM turns
WHERE regexp_matches(lower(ltrim(left(text, 200))),
      '\A(\[request interrupted by user\]|<turn_aborted>|response was interrupted by the user)')
