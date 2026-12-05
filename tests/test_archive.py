# tests/test_archive.py
import tarfile, io, zstandard
from agent_lore.config import Config
from agent_lore.collect import collect
from agent_lore.archive import archive_week
from tests.test_collect import SRC, _mk
def test_archive_contains_week_files(tmp_path):
    home = tmp_path / "home"; _mk(home, "p/a.jsonl", '{"a":1}\n')
    cfg = Config(machine="laptop", data_dir=tmp_path / "data", dev_roots=[])
    collect(cfg, [SRC], home=home); out = archive_week(cfg)
    raw = zstandard.ZstdDecompressor().stream_reader(out.open("rb")).read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        assert t.getnames() == ["claude_code/p/a.jsonl"]
    assert archive_week(cfg) == out
