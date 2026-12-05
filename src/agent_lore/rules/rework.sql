-- rule: rework | the same file edited 5 or more times in one session
-- Scratch and temp files (scratchpads, /tmp, /var/folders, %TEMP%) don't count.
SELECT sid, min(turn_seq) AS turn_from, max(turn_seq) AS turn_to, 1 AS severity,
       json_object('file', key_arg, 'edits', count(*), 'failed', count(*) FILTER (WHERE is_error))::VARCHAR
FROM tool_calls
WHERE tool_class = 'edit' AND key_arg IS NOT NULL AND key_arg <> ''
  AND NOT regexp_matches(lower(replace(key_arg, '\', '/')), '(\A|/)(tmp|temp|scratchpad)/|\A/var/folders/|/appdata/local/temp/')
GROUP BY sid, key_arg
HAVING count(*) >= 5
