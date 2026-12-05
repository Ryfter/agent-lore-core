import pytest
from agent_lore.projects import normalize_project
ROOTS = ["/Users/user/Dev", "D:\\dev", "C:\\development", "C:\\dev"]
@pytest.mark.parametrize("cwd,expected", [
    ("/Users/user/Dev/ProjectA", ("ProjectA", None)),
    ("/Users/user/dev/ProjectA/src", ("ProjectA", None)),
    ("D:\\dev\\ProjectA\\x", ("ProjectA", None)),
    ("C:\\Development\\projectd", ("projectd", None)),
    ("/Users/user/Dev/ProjectB/.claude/worktrees/feature-one", ("ProjectB", "feature-one")),
    ("/Users/user/Dev/projectb-worktrees/WT-demo-feature", ("projectb", "WT-demo-feature")),
    ("/private/tmp/claude-501/-Users-user-Dev-projecte/abc/scratchpad", ("projecte", None)),
    ("/private/tmp/grok-neutral", ("(scratch)", None)),
    ("/Users/user", ("(none)", None)),
    (None, ("(none)", None)),
])
def test_normalize(cwd, expected):
    assert normalize_project(cwd, ROOTS) == expected
