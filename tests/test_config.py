# tests/test_config.py
from agent_lore.config import load
def test_load_example(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('machine = "laptop"\ndata_dir = "%s"\ndev_roots = ["/Users/user/Dev"]\n' % tmp_path.as_posix())
    c = load(p); assert c.machine == "laptop" and c.data_dir == tmp_path and c.lmstudio_url == "http://localhost:1234/v1"


def test_repo_roles_load_lowercased(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('machine = "m"\nrepo_roles = { RulesRepo = "rules" }\n')
    assert load(p).repo_roles == (("rulesrepo", "rules"),)
    p.write_text('machine = "m"\n')
    assert load(p).repo_roles == ()
