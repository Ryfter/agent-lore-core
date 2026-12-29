import pytest


@pytest.fixture(autouse=True)
def git_identity(tmp_path_factory, monkeypatch):
    """Tests commit to throwaway repos, which must work on a machine with no git name or email set."""
    path = tmp_path_factory.mktemp("git") / "config"
    path.write_text("[user]\n\tname = test\n\temail = test@localhost\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(path))


@pytest.fixture
def symlinks(tmp_path):
    """Skip where the account may not create symlinks (Windows without developer mode or admin)."""
    try:
        (tmp_path / "symlink-probe").symlink_to(tmp_path)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    (tmp_path / "symlink-probe").unlink()
