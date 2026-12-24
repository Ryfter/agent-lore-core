"""The Mac/Linux scripts' shared lock, run with a fake uv."""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


pytestmark = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="bash script")


def _run(tmp_path, name, owner=None, sleep="exit 0", hours=None):
    """Run one script against a lock `hours` old (default: dated 1970), with fake stat, sleep and uv."""
    bin_dir, home = tmp_path / "bin", tmp_path / "home"
    (tmp_path / "repo" / "scripts").mkdir(parents=True)
    bin_dir.mkdir()
    lock = home / ".cache" / "agent-lore.lock"
    lock.mkdir(parents=True)
    if owner is not None:
        (lock / "pid").write_text(f"{owner}\n")
    then = 0 if hours is None else time.time() - hours * 3600
    os.utime(lock, (then, then))
    # GNU stat: -c %Y is the mtime, -f means "file system" and prints words.
    (bin_dir / "stat").write_text(f'#!/bin/sh\n[ "$1" = -c ] && {{ echo {int(then)}; exit 0; }}\necho "  File: x"\n')
    (bin_dir / "sleep").write_text(f"#!/bin/sh\n{sleep}\n")
    (bin_dir / "uv").write_text('#!/bin/sh\necho "uv $*"\n')
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    # The script puts system folders first on PATH; point it at the fakes so the real uv can never run.
    text, n = re.subn(r"(?m)^export PATH=.*$", f'export PATH="{bin_dir}:$PATH"', (SCRIPTS / name).read_text())
    assert n == 1
    copy = tmp_path / "repo" / "scripts" / name
    copy.write_text(text)
    done = subprocess.run(["bash", str(copy)], env={**os.environ, "HOME": str(home)}, capture_output=True,
                          text=True, timeout=20)
    return done, lock


BOTH = ["weekly-backup.sh", "nightly.sh"]


@pytest.mark.parametrize("name", BOTH)
def test_a_leftover_lock_is_cleared_where_stat_is_gnu(tmp_path, name):
    done, lock = _run(tmp_path, name)
    assert done.returncode == 0, done.stderr
    assert "agent-lore collect" in done.stdout
    assert not lock.exists()


@pytest.mark.parametrize("name", BOTH)
def test_a_dead_owner_frees_the_lock_at_once(tmp_path, name):
    gone = subprocess.Popen(["true"])
    gone.wait()
    done, lock = _run(tmp_path, name, owner=gone.pid, sleep="kill $PPID")
    assert done.returncode == 0, done.stderr
    assert not lock.exists()


@pytest.mark.parametrize("name", BOTH)
def test_a_long_run_that_is_still_alive_keeps_its_lock(tmp_path, name):
    # The fake sleep ends the script the first time it decides to wait.
    done, lock = _run(tmp_path, name, owner=os.getpid(), sleep="kill $PPID", hours=3)
    assert "agent-lore collect" not in done.stdout
    assert lock.exists()
