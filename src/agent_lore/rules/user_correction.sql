-- rule: user_correction | human user turn after an assistant turn (system lines skipped) that reads like a correction (candidate)
WITH t AS (
  SELECT sid, seq, role, user_kind, text,
         lower(replace(left(text, 300), '’', '''')) AS body,
         lag(role) OVER (PARTITION BY sid ORDER BY seq) AS prev_role,
         lag(seq) OVER (PARTITION BY sid ORDER BY seq) AS prev_seq
  FROM turns
  WHERE role IS DISTINCT FROM 'system'
)
SELECT sid, prev_seq, seq, 1, json_object('text', left(text, 200))::VARCHAR
FROM t
WHERE role = 'user'
  AND user_kind = 'human'
  AND prev_role = 'assistant'
  AND regexp_matches(body, '\A\s*(no[,.! ]|nope|stop\b|wait\b|wrong\b|actually\b|hold on|undo\b|revert\b|i said\b|don''t\b|do not\b|why did you\b|you (didn''t|did not|forgot|missed|broke)\b|that''s (not|wrong|incorrect)|that is (not|wrong)|not what i)|\b(that''s not what i|you''re wrong|you are wrong|i told you|i already said|as i said|not what i asked|you ignored|you didn''t read|that is wrong|that''s wrong|incorrect\b|you misunderstood|please don''t|stop doing)\b')
