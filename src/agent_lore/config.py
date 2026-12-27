from __future__ import annotations
import re
import os, sys, tomllib
from dataclasses import dataclass
from pathlib import Path

def default_path() -> Path:
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / "agent-lore" / "config.toml"
    return Path.home() / ".config" / "agent-lore" / "config.toml"

@dataclass(frozen=True)
class Config:
    machine: str
    data_dir: Path
    dev_roots: list[str]
    lmstudio_url: str = "http://localhost:1234/v1"
    # Where `push` sends archives (ssh target and its data dir). Empty on the archive host itself.
    archive_host: str = ""
    archive_host_dir: str = ""
    # Drop box for a producer with no route to the archive host: a private git repo URL. The producer also sets
    # archive_host = "inbox"; the archive host sets only inbox_repo and takes archives out with `inbox`.
    inbox_repo: str = ""
    # Archive host: producers to fetch archives from with `pull`, as {host, dir, machine} tables.
    pull_from: tuple[dict, ...] = ()
    # Sessions whose cwd matches one of these globs are kept in the backup but left out of lore.duckdb.
    exclude_cwds: tuple[str, ...] = ()
    # Repo folder name (lowercase) -> a role tag recorded in the collection manifest, e.g. the repo that holds
    # your global rules. Empty means no repo is tagged.
    repo_roles: tuple[tuple[str, str], ...] = ()
    # Tier-2 judge (docs/architecture.md), off until a mode is set. "local": judge_model on LM Studio ("+nothink" turns
    # reasoning off); setting judge_model alone also means local. "mixed": Jev (TYPESAFE_API_KEY) judges every
    # flag and the Grok CLI re-judges the ones Jev scores at least judge_escalate_at. Both modes were picked on
    # the gold set; a flag is confirmed when the last judge's p is at least judge_confirm_at.
    judge_mode: str = ""
    judge_model: str = ""
    judge_urls: tuple[str, ...] = ()  # tried in order; empty means lmstudio_url
    judge_max_per_run: int = 300
    # Wall-clock budget for one run (0: none). The run stops starting flags after this many minutes, so a
    # night's run judges as many as fit instead of a fixed count; judge_max_per_run stays as the ceiling.
    judge_max_minutes: int = 0
    judge_confirm_at: float = 0.5
    judge_escalate_at: float = 0.4
    judge_load: bool = False  # local mode on the LM Studio host: load judge_model with enough context for the run
    # Rules whose flags the judge never sees. token_hog marks big file writes and long thinking, usually normal
    # work; it stays in the report as a cost figure.
    judge_skip_rules: tuple[str, ...] = ("token_hog", "interrupt", "long_session")
    # Tier-3 proposals (docs/architecture.md). draft_model writes them (empty: judge_model). rule_targets are the global
    # instruction locations each agent loads, as {agent, repo, path}: repo is a project name under a dev root
    # and path is inside it; a path ending in "/" is a folder of rule files (a fix may add a new file there).
    # Project instruction files (CLAUDE.md, AGENTS.md, GEMINI.md) are found without configuration.
    draft_model: str = ""
    rule_targets: tuple[dict, ...] = ()
    proposals_per_week: int = 5
    # Nightly diary, archive host. Off until diary_enabled, so a pushed build does not write one before
    # it has been read. An empty diary_model means judge_model. quiet_status_url is the quiet page;
    # host_repo is this repo's folder on the archive host.
    # `usage` deletes LM Studio server logs older than this many days, once counted. 0 keeps them all.
    lmstudio_log_days: int = 0
    diary_enabled: bool = False
    diary_model: str = ""
    quiet_status_url: str = ""
    host_repo: str = ""

    @property
    def diary_model_name(self) -> str:
        """Model id for the diary: diary_model, else judge_model, without a +nothink suffix."""
        return (self.diary_model or self.judge_model).removesuffix("+nothink")

    @property
    def judge_kind(self) -> str:
        return self.judge_mode or ("local" if self.judge_model else "")

    @property
    def judge_name(self) -> str:
        """The name incidents are stored under; changing mode or model starts a fresh set of answers."""
        if self.judge_kind == "mixed":
            return f"mixed:jev>grok-cli@{self.judge_escalate_at:g}"
        return self.judge_model if self.judge_kind == "local" else ""

def load(path: Path | None = None) -> Config:
    raw = tomllib.loads((path or default_path()).read_text(encoding="utf-8-sig"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", str(raw["machine"])):
        raise ValueError("machine must be a short plain name: letters, digits, . _ -")
    return Config(machine=raw["machine"], data_dir=Path(raw.get("data_dir", "~/AgentTranscripts")).expanduser(),
                  dev_roots=[os.path.expanduser(r) for r in raw.get("dev_roots", [])], lmstudio_url=raw.get("lmstudio_url", "http://localhost:1234/v1"),
                  archive_host=raw.get("archive_host", ""), archive_host_dir=raw.get("archive_host_dir", ""),
                  inbox_repo=raw.get("inbox_repo", ""),
                  pull_from=tuple(raw.get("pull_from", [])),
                  exclude_cwds=tuple(raw.get("exclude_cwds", [])),
                  repo_roles=tuple((str(k).lower(), str(v)) for k, v in raw.get("repo_roles", {}).items()), judge_model=raw.get("judge_model", ""),
                  judge_urls=tuple(raw.get("judge_urls", [])),
                  judge_max_per_run=int(raw.get("judge_max_per_run", 300)),
                  judge_max_minutes=int(raw.get("judge_max_minutes", 0)),
                  judge_mode=raw.get("judge_mode", ""), judge_confirm_at=float(raw.get("judge_confirm_at", 0.5)),
                  judge_escalate_at=float(raw.get("judge_escalate_at", 0.4)),
                  judge_load=bool(raw.get("judge_load", False)),
                  judge_skip_rules=tuple(raw.get("judge_skip_rules", list(Config.judge_skip_rules))),
                  draft_model=raw.get("draft_model", ""), rule_targets=tuple(raw.get("rule_targets", [])),
                  proposals_per_week=int(raw.get("proposals_per_week", 5)),
                  lmstudio_log_days=int(raw.get("lmstudio_log_days", 0)),
                  diary_enabled=bool(raw.get("diary_enabled", False)), diary_model=raw.get("diary_model", ""),
                  quiet_status_url=raw.get("quiet_status_url", ""), host_repo=raw.get("host_repo", ""))
