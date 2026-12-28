-- rule: permission_denied | a tool call blocked by a permission check, classifier, hook, sandbox or tool policy
-- A user saying no to a tool call is `interrupt`, not this rule.
SELECT sid, turn_seq AS turn_from, turn_seq AS turn_to, 2 AS severity,
       json_object('tool', tool_name, 'key_arg', key_arg, 'error', left(error_text, 300))::VARCHAR AS evidence
FROM tool_calls
WHERE is_error
  AND regexp_matches(lower(left(error_text, 600)),
      '\A(\S+ hook error: )?blocked\b|\A<tool_use_error>blocked|requires approval|requires permissions|permission for this action was denied|denied by|is not allowed|not permitted|permission denied|access denied|access to .{1,40} is blocked|sandbox(ed)? (denied|blocked|violation)|eacces|rejected by (policy|the policy|sandbox)|blocked by (the )?(read-only )?sandbox|windows sandbox: .{0,80}access is denied')
  AND NOT regexp_matches(lower(left(error_text, 600)), 'doesn''t want to proceed|interrupted by user|\[remote rejected\]|in a regex')
