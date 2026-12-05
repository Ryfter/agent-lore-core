-- rule: subagent_limit | a subagent call that failed, timed out or hit a usage, rate or turn limit
SELECT sid, turn_seq AS turn_from, turn_seq AS turn_to, 2 AS severity,
       json_object('tool', tool_name, 'key_arg', key_arg,
                   'result', left(coalesce(error_text, result_text), 300))::VARCHAR
FROM tool_calls
WHERE tool_class = 'subagent'
  AND (is_error OR regexp_matches(lower(left(coalesce(result_text, ''), 400)),
      '"timed_out":\s*true|wait timed out|\A(error:? )?.{0,60}(rate.?limit|usage limit|hit your limit|quota|max(imum)? turns)|"errored":\s*"[^"]*(usage limit|rate.?limit)|context (window|length) exceeded|ran out of context'))
