# agent-lore-core

**Your coding agents already write down everything they do. agent-lore-core keeps it, finds what keeps going wrong,
helps you fix it, and tells you whether the fix worked.**

![The weekly pipeline: collect, archive, push, unpack, ingest, detect, judge, patterns, propose, review, outcomes, report](docs/img/pipeline.svg)

It reads the conversation history that Claude Code, Codex, Gemini/Antigravity, Grok, Kiro, Cursor, OpenCode, Command Code and several smaller tools already keep on
your disk, copies it somewhere safe before the agents purge it, finds the places where an agent wasted your time (failed
tool calls, retry loops, rework, permission walls), has a local model judge which of those were real, groups the real
ones into recurring patterns, and drafts a small fix for the worst ones. You review each fix. Later it measures whether
the problem got less common. Everything runs on your machines and local models.

> **Status:** early, used daily by its author, MIT licensed. Setup is by hand today, and scheduling scripts exist for
> macOS and Windows (Linux needs a cron line; see [Run it every week](#run-it-every-week)). Issues and pull requests are
> welcome.
>
> **Early access.** Collecting, finding and reporting are what get used every day. [Recovering](#recovering) from a lost
> or damaged data folder is the least tested part, so keep your own backup of it.

## Contents

- [Why this exists](#why-this-exists)
- [Why it matters](#why-it-matters)
- [Who it is for](#who-it-is-for)
- [Use cases](#use-cases)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Run it every week](#run-it-every-week)
- [Run it every night](#run-it-every-night-optional)
- [Using it day to day](#using-it-day-to-day)
- [Finding a past session](#finding-a-past-session)
- [Reading the weekly report](#reading-the-weekly-report)
- [Configuration](#configuration)
- [Choosing a judge model](#choosing-a-judge-model)
- [Privacy and safety](#privacy-and-safety)
- [What it can and cannot tell you](#what-it-cannot-tell-you)
- [FAQ](#faq)
- [Contributing](#contributing)
- [Inspired by](#inspired-by)
- [License](#license)

## Why this exists

If you use coding agents every day, you are already writing the best dataset about how you and your agents work: every
prompt, every tool call, every error, every correction. Almost nobody looks at it. Three things go wrong:

1. **The history disappears.** Agents clean up after themselves. Claude Code, for example, deletes sessions after 30
   days by default (the `cleanupPeriodDays` setting changes this; don't set it to `0`). The record of how you worked
   last quarter is gone before you think to look.
2. **The same mistakes repeat.** An agent edits a file it never read. It chains `sleep` onto a command the safety
   classifier blocks. It tries `rm -rf` again after being told no. Each costs a turn, and nobody counts the turns.
3. **Instruction files are guesswork.** `CLAUDE.md`, `AGENTS.md`, rules, hooks and skills get written from memory and
   frustration. When you add a rule, you never find out whether it helped.

agent-lore-core closes that loop with evidence: keep everything, find what repeats, propose a fix, measure the result.

![The improvement loop: observe, judge, find patterns, draft a fix, you review, measure](docs/img/loop.svg)

## Why it matters

- **Your time.** A failed tool call or a repeated correction is a wasted turn. Multiply by hundreds of sessions and it is
  hours a month. Seeing the ten costliest patterns tells you where fixes pay off.
- **Your rules get better, on purpose.** A rule drafted from 40 real failures, with examples attached, is more likely to
  be useful than one written after a bad afternoon. And because outcomes are measured, rules that do nothing can be
  dropped instead of piling up.
- **You own your history.** The archive is plain files on your disk. You can search it, back it up, and feed it to
  other tools. Nothing depends on a vendor keeping it.
- **You can compare agents honestly.** Which agent fails the same way most often? Which one needs the most
  corrections? The same data answers it.
- **It keeps working as agents change.** The collectors and parsers are the only agent-specific parts. New models and
  new rules show up in the data without any change to the pipeline.

## Who it is for

- **A developer who uses more than one coding agent** and wants one place for all the history.
- **Someone maintaining instruction files or hooks** (`CLAUDE.md`, `AGENTS.md`, rules, skills) who wants evidence about
  what to change.
- **A team lead** who wants each person's agents to improve; every person runs their own copy and shares the fixes, not
  the transcripts.
- **Anyone who wants a long-term record** of their agent work, for audit, for learning, or for later experiments.

It is probably not for you if you use an agent a few times a week (there will be too little data to find patterns) or
if you cannot run a local model and are unwilling to send excerpts to a hosted one (the judge step needs a model; the
collect, archive, ingest, detect and report steps do not).

## Use cases

### 1. Stop losing your history
Run `collect` and `archive` weekly. Your chats are copied and compressed into one file per week, outside any
agent's own folder. Old weeks are never pruned (running the same week again replaces that week's file). *Why it matters:* the agents' own retention
policies are not yours to control.

### 2. Find out where your agents waste turns
`detect` applies cheap rules (the same tool failing repeatedly, an edit rolled back, a permission denied, you
correcting the agent) and `judge` asks a local model which flags were real. The weekly report ranks recurring patterns
by cost. *Typical findings:* an agent editing files it has not read; commands blocked by a safety classifier for the
same reason every time; shell quoting mistakes; a project instruction the agent keeps ignoring.

### 3. Write instruction files from evidence
`propose` drafts a short rule for each costly pattern, with the real examples. You read it, accept or reject it, and
accepting creates a branch in the target repository. Nothing touches your main branch.

### 4. Measure whether a rule helped
Once a fix is merged, `review sync` marks it live and the report compares the pattern's rate per 100 sessions before and
after. It waits for enough data before giving a verdict, and it says "insufficient data" when it cannot tell.

### 5. Turn a repeated mistake into a guard
Some patterns are not fixable with a sentence. When an agent repeats an action even though a guard already blocked it,
`propose` can draft a *design* note instead of a rule: change a hook, a tool or a setting. The note says what to build
and how to test it.

### 6. Compare agents and models
Every turn is stored with its agent and model. Slice the database by agent, project, tool or rule to see who fails most,
where, and when it started.

### 7. Keep a record for audit or learning
The database is plain DuckDB over plain files. Ask your own questions in SQL: which projects burn the most tokens,
what you ask for most, how long sessions run.

### 8. Build a personal corpus (carefully)
Because the archive is complete and structured, it can feed your own experiments: search over past sessions, a style
profile, or training data for a small local model. Read [Privacy and safety](#privacy-and-safety) first: the raw files
hold secrets and other people's information, and model output may carry the provider's terms.

## How it works

Four ideas, in order of importance:

1. **Raw is the truth; the database is derived.** The copied files are a mirror of what your agents wrote: they are
   updated when a source file changes and never pruned. `lore.duckdb` can be deleted and rebuilt by `ingest` at any time (judge verdicts live in it
   and would have to be judged again). See [Recovering](#recovering).
2. **Code first, models only where code cannot decide.** Parsing, counting, grouping and scheduling are plain code. A
   model decides only "was this flag a real problem?", "are these two patterns the same?" and "what would fix it?", and
   every model answer is checked by code.
3. **Local first.** Models run on an OpenAI-compatible endpoint you control, such as LM Studio.
4. **You decide.** Proposals are branches. Nothing is applied automatically.

### From a mountain of chat to a handful of fixes

![A funnel from about a hundred thousand turns to a few accepted fixes](docs/img/funnel.svg)

### The weekly steps

| Step | What it does | Needs a model |
|---|---|---|
| `collect` | Copies new or changed history files into `raw/<machine>/<agent>/`, skipping files whose size and modification time are unchanged. | no |
| `archive` | Writes the week's new files to `archive/<machine>/YYYY-Www.tar.zst`. | no |
| `push`, `pull`, `inbox`, `unpack` | Move archives from other machines to the archive host (they send over ssh, the host fetches, or a drop-box repository) and unpack them. | no |
| `uncollected` | Lists chat histories on this machine that no source collects. | no |
| `ingest` | Parses every agent's format into sessions, turns and tool calls in DuckDB. Known secret patterns are removed first. | no |
| `detect` | Rules flag candidate problems: repeated failures, rework, permission denials, corrections and more. | no |
| `judge` | A model reads each flag with its surrounding turns and says whether it was a real problem and what kind. | yes |
| `patterns` | Groups confirmed incidents by category, tool and a normalized error signature; ranks by cost. | no |
| `merge` | A model folds near-duplicate patterns together and writes a two-sentence summary. | yes |
| `propose` | For the top new patterns, drafts a short rule or a design note (at most a few a week). | yes |
| `review` | You list, read, accept, reject or defer proposals. Accepting makes a branch. | no |
| `report` | Writes the weekly Markdown report. | no |
| `surface` | Writes patterns and fixes as scrubbed Markdown notes plus an index, for other tools to read. | no |

### Where your data lives

![Producers send weekly archives to one archive host that holds raw files, archives, the database and reports](docs/img/machines.svg)

You can run everything on one machine. With several, each machine collects and archives its own history, and one
*archive host* receives the others' archives, ingests everything and runs the analysis. A machine that cannot reach the
host directly can send through a private git repository used as a drop box, which the host empties after it verifies
each archive.

```
<data_dir>/
  raw/<machine>/<agent>/...        copies of history files, never pruned
  archive/<machine>/YYYY-Www.tar.zst
  lore.duckdb                      derived: sessions, turns, tool calls, flags, incidents, patterns
  proposals/                       one JSON file per drafted fix
  reports/YYYY-Www.md
```

### The life of a fix

```mermaid
sequenceDiagram
    autonumber
    participant A as Your agents
    participant L as agent-lore-core
    participant Y as You
    participant R as Target repository
    A->>L: chats saved to disk (collect, archive, ingest)
    L->>L: rules flag problems, a model judges, patterns are grouped
    L->>Y: weekly report + a drafted fix (propose)
    Y->>L: review accept
    L->>R: new branch with the rule (never main)
    Y->>R: you merge the branch
    L->>R: review sync notices the text is on the default branch
    L->>L: compare the pattern's rate 28 days before and after
    L->>Y: verdict in the report: worked, partly, did not work, or insufficient data
```

### Proposal states

```mermaid
stateDiagram-v2
    [*] --> pending: propose drafts a fix
    pending --> accepted: accept (makes a branch)
    pending --> rejected: reject (not proposed again)
    pending --> deferred: defer
    deferred --> pending: after 28 days
    accepted --> live: you merge, review sync
    live --> measured: 14+ days and enough sessions
    measured --> [*]: worked or partly
    measured --> pending: did not work, drafted again
```

## Quick start

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). The collect, archive, ingest, detect and report
steps need nothing else.

```bash
git clone <this repository's URL> agent-lore-core
cd agent-lore-core
uv sync

# Config lives in ~/.config/agent-lore/config.toml (Windows: %APPDATA%\agent-lore\config.toml)
mkdir -p ~/.config/agent-lore
cp config.example.toml ~/.config/agent-lore/config.toml
$EDITOR ~/.config/agent-lore/config.toml     # set machine, data_dir, dev_roots

uv run agent-lore collect       # copy your agents' history into <data_dir>/raw
uv run agent-lore archive       # write this week's compressed archive
uv run agent-lore ingest        # parse everything into <data_dir>/lore.duckdb
uv run agent-lore detect        # run the rules and store flags
uv run agent-lore report        # writes <data_dir>/reports/YYYY-Www.md
uv run agent-lore doctor        # checks the setup and when each stage last ran
```

Open the report. Without a judge it already shows pipeline health, activity by agent, the rules that fired and the most
repeated errors. That alone usually surprises people.

`data_dir` holds your raw conversations. Keep it outside this repository and on an encrypted disk.

### Add the judge and the fix proposals (optional)

1. Install [LM Studio](https://lmstudio.ai/) (or any OpenAI-compatible server), load an instruction-following model and
   start its server.
2. In your config, set `judge_mode = "local"` and `judge_model` to the model's identifier (see
   [Choosing a judge model](#choosing-a-judge-model)), and add a `[[rule_targets]]` entry for each place agents load
   global instructions from.
3. Run the rest of the chain:

```bash
uv run agent-lore judge --limit 50     # start small
uv run agent-lore patterns
uv run agent-lore merge
uv run agent-lore propose
uv run agent-lore report
```

## Run it every week

Patterns need weeks of data. Run the whole chain weekly.

**macOS and Linux** (a plain script plus cron or launchd):

```bash
#!/bin/bash
# ~/bin/agent-lore-weekly.sh  (chmod +x)
set -euo pipefail
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd /path/to/agent-lore-core
for stage in collect archive ingest detect judge patterns merge propose report; do
  uv run --quiet agent-lore "$stage"
done
```

```
# crontab -e    (Monday 23:11, change to taste)
11 23 * * 1  /home/user/bin/agent-lore-weekly.sh >> /home/user/agent-lore.log 2>&1
```

On macOS you can use launchd instead of cron; `scripts/weekly-backup.sh` is a ready-made collect, archive and push script
for producer machines. On Linux the same cron line works; a systemd timer is equivalent. Scheduling on Linux is not
tested by the author yet; tell us what you find.

**Windows:** `scripts/weekly-backup.ps1` runs the producer steps, and with `-ArchiveHost` the full analysis chain. Create a
Task Scheduler task that runs
`powershell -NoProfile -ExecutionPolicy Bypass -File C:\path\to\agent-lore-core\scripts\weekly-backup.ps1 -ArchiveHost`
weekly. The model steps wait for 24,000 MiB of free video memory; `-GpuFreeMiB` changes that. With only one machine, add `-WaitMinutes 0` so it does not wait an hour for other machines' archives.

**A Windows archive host reached over ssh** must use PowerShell as the OpenSSH shell (the default is `cmd.exe`). In an
elevated PowerShell on that machine:

```powershell
New-ItemProperty -Path HKLM:\SOFTWARE\OpenSSH -Name DefaultShell -PropertyType String -Force `
  -Value C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe
```

**Several machines.** Set `archive_host = "user@host"` and `archive_host_dir` on each producer so `push` sends its
archive over ssh. On the archive host run the full chain (it starts with `inbox` and `unpack`). With no direct route,
set `inbox_repo` and `archive_host = "inbox"` to use the drop box. Give it a new private repository used for nothing
else: agent-lore commits to it, and clears its history once it is empty.

If a producer should not hold a login to the archive host (a work computer, say), turn it around: leave `archive_host`
out on that Windows producer, run `scripts/producer.ps1` there, and give the host a `[[pull_from]]` entry (see
`config.example.toml`). The host logs in to the producer, reads its archives and checks each one's sha256. A producer
that is switched off is skipped until next time.

## Run it every night (optional)

The nightly run keeps search current and writes the diary, so yesterday's work can be found today.

| Machine | Script | What it runs |
|---|---|---|
| Producer (macOS) | `scripts/nightly.sh` | `collect`, `archive`, `push` |
| Archive host (Windows) | `scripts/nightly.ps1` | `collect`, `inbox`, `unpack`, `ingest`, `index`, then the diary |

Schedule the producers before the host. The author uses 1:11 am and 2:11 am:

```
# macOS producer, crontab -e
11 1 * * *  /path/to/agent-lore-core/scripts/nightly.sh >> /home/user/agent-lore-nightly.log 2>&1
```

On Windows, create a Task Scheduler task that runs
`powershell -NoProfile -ExecutionPolicy Bypass -File C:\path\to\agent-lore-core\scripts\nightly.ps1` on the nights
the weekly task does not run. Name the weekly task `agent-lore weekly backup`: the nightly script skips itself while a
task of that name is running, and the weekly run ends with its own `index` and diary.

The diary is **new and lightly tested**. It stays off until you set `diary_enabled = true`, so run
`uv run agent-lore diary` yourself first and read what it writes. It sends excerpts of your conversations to
`lmstudio_url`, so keep that pointed at your own machine. With `judge_load = true` it loads that model through
LM Studio's `lms` command and unloads it afterwards. With LM Studio on the same machine (`localhost:1234`) the model
must already be loaded otherwise; any other OpenAI-compatible server just has to be serving it. On one machine that is not Windows, run
`collect`, `ingest`, `index`, `diary --scheduled` and `index` again from cron. On a Windows host the nightly
scripts wait for 24,000 MiB of free video memory before using a model; lower it
with `-GpuFreeMiB` to suit your card. Name the nightly task `agent-lore nightly`, so the weekly run can wait for it.

## Recovering

`ingest` reads the list of files in `<data_dir>/state/`, so back up the whole data folder, not only `raw/`. If `state/`
is lost, run `uv run agent-lore restore` and then `ingest`. `restore` lists everything under `raw/` again and brings back
from `archive/` any file `raw/` no longer has; it changes nothing already on disk. When a week's archive would be
rewritten without something it held (a file is gone, or changed other than by growing), the old versions are kept beside
it in `<week>.tar.zst.kept-<time>`. Nothing reads those files by itself, so unpack one by hand if you need it, and
nothing deletes them, so check their size now and then. Databases change in place, so they are the usual contents.
Recovery is the least tested part of this project: keep your own backup of the data folder. Keep the same `machine` and
`data_dir` in your config. `ingest` warns you when it finds files that are not listed.

## Using it day to day

```bash
uv run agent-lore doctor                          # is everything healthy, and when did each stage last run?
uv run agent-lore usage                           # calls per model (LM Studio, Ollama, Strata, Unsloth): counts, no text
                                                  # lmstudio_log_days = 14 also deletes older logs
uv run agent-lore review list                     # proposals waiting for you
uv run agent-lore review show <id>                # the problem, the evidence, the target file, the diff
uv run agent-lore review accept <id>              # makes a branch in the target repo (never main)
uv run agent-lore review reject <id> --reason "not worth a rule"
uv run agent-lore review defer <id>               # it comes back after four weeks
uv run agent-lore review sync                     # after you merge: marks accepted fixes live
uv run agent-lore review outcomes                 # did the pattern's rate drop?
uv run agent-lore review record --pattern <id> --title "a hook I wrote" --date 2026-01-15 --agents claude_code
```

`review record` lets you log a fix you made by hand so it is measured like any other.

Typical rhythm: read the report on Monday morning, review the new proposals (a few minutes), merge the ones you like,
and run `review sync` so the outcome clock starts.

## Finding a past session

`agent-lore index` builds a search file from everything loaded (no model), and `agent-lore find` reads only that file:

```bash
# prefix each with `uv run`
agent-lore find "login redirect"               # every word must appear somewhere in the session
agent-lore find --since 2026-01-01 --project web "login"
agent-lore find --show <session id>            # what you and the agent said in it
agent-lore day 2026-01-15                      # that day's diary file
```

Run `agent-lore index` first, and again after new sessions are loaded (the nightly run does this).

Each result shows the day, machine, agent, project, the matching line and, for Claude Code and Codex, the command
that reopens the session. `agent-lore diary` writes a short daily Markdown diary with a local model; the files stay in
your data folder. From another machine, set `archive_host` and `host_repo` and `find` and `day` run on the archive host
over ssh.

## Reading the weekly report

| Section | What to look for |
|---|---|
| Pipeline health | Each stage's last run and result. A stage that failed or was skipped shows here. |
| Machines | Which machines checked in, and when they last had activity. |
| Judge coverage | The share of flags the judge has looked at, by week. Outcome verdicts wait for 80%. |
| Top patterns | The costliest recurring problems, with counts, sessions, projects, agents and a weekly trend. |
| Proposals waiting for review | Drafted fixes: target file, incident count, title. |
| Outcomes of accepted fixes | Before and after rates per 100 sessions, with a verdict and why. |
| Rule statistics | How noisy each rule is: the share of its judged flags that were real. A rule that is mostly noise should be tuned or dropped. |
| Most repeated this week | The most frequent errors, by tool. |

## Configuration

The config is TOML. `config.example.toml` has every key with comments. The ones you will touch most:

| Key | Meaning |
|---|---|
| `machine` | A short name for this computer; it labels everything it collects. |
| `data_dir` | Where raw files, archives, the database and reports live. Keep it outside the repo. |
| `dev_roots` | Folders that hold your projects. Used to name the project each session belongs to. |
| `exclude_cwds` | Back these sessions up but leave them out of analysis (case-insensitive globs on the working folder). |
| `lmstudio_url` | Your OpenAI-compatible endpoint, default `http://localhost:1234/v1`. |
| `archive_host`, `archive_host_dir` | Producers: where to push weekly archives over ssh. |
| `pull_from` | Archive host: Windows producers to fetch archives from. |
| `inbox_repo` | A new private git repository, used for nothing else, as a drop box when there is no direct route. |
| `judge_mode`, `judge_model`, `judge_urls` | Turn the judge on and choose the model and endpoints. |
| `judge_confirm_at` | The probability above which a flag counts as a real problem. |
| `judge_max_per_run`, `judge_max_minutes` | Ceilings on one judge run, so it cannot run forever. |
| `judge_skip_rules` | Rules never sent to the judge (noisy rules are cheaper to leave out). |
| `draft_model`, `proposals_per_week` | The model that drafts fixes and how many to draft per week. |
| `diary_enabled`, `diary_model` | Turn on the scheduled diary and choose its model (default `judge_model`). |
| `judge_load` | Load the model with LM Studio's `lms` for a run and unload it after. |
| `host_repo` | Producers: the repository folder on the archive host, for `find` and `day` over ssh. |
| `quiet_status_url` | Optional. A status page of your own that pauses model work while it says `Quiet until`; most people leave it unset. |
| `rule_targets` | Where each agent loads global instructions from, so proposals can find them. |

## Choosing a judge model

The exact questions the judge is asked, and every other prompt, are in [docs/prompts.md](docs/prompts.md). To gather
someone else's history with their own agent, use [docs/collect-prompt.md](docs/collect-prompt.md).

The judge reads a few turns around each flag and answers: was this a real problem, how costly, what category. A larger
instruction-following model is more accurate; a small one is faster and cheaper. **Measure on your own data before you
trust any judge.** The repository has the tools:

```bash
uv run agent-lore eval-sample      # draw a sample of flags to label
uv run agent-lore gold             # label them yourself (resumes where you stopped)
uv run agent-lore eval-sweep --models lms:<model-id> --evalset <sample.jsonl> --labels <labels.jsonl>
uv run agent-lore eval-score --evalset <sample.jsonl> --labels <labels.jsonl>
```

The author's best local judge was a 27-billion-parameter model that fits a 24 GB GPU. Your results will differ with your
data. A hosted judge is possible but sends excerpts off your machine; read [Privacy and safety](#privacy-and-safety)
before enabling one. `eval-label`, and `eval-sweep` with hosted models, refuse to run without `--allow-hosted`.

## Privacy and safety

- **Nothing leaves your machines unless you configure it to**: a remote archive host, a drop-box repository or a hosted
  judge (including a model endpoint URL that points at another machine). There is no telemetry.
- **Secrets are removed on the way into the database and before any judge sees text.** The patterns cover common API
  keys and tokens, private key blocks and `.env`-style assignments. Pattern matching cannot catch every secret (a password typed after a\n  colon mid-sentence is only recognised when it is eight characters or more and holds a digit),
  so treat the database and judge excerpts as sensitive too.
- **Each collect also records your setup:** repository paths, branches and commit ids under your dev folders, OS and
  agent versions, and hashes (not contents) of rule, hook and settings files. It travels with the archives.
- **The raw copies are not scrubbed.** They keep what your agents wrote, secrets included (only the sign-in tables of some app databases are dropped). Treat the data
  folder as sensitive: encrypt the disk, back it up encrypted, and rotate any secret that has ever appeared in a chat.
- **Personal information is not removed.** Names, email addresses and other people's data in your conversations stay in
  the data. Review before sharing anything.
- **Fixes are branches.** Nothing is applied automatically, and each accepted fix is a diff you read first.
- **If you plan to train a model or share data:** the transcripts include text written by model providers and by your
  tools, and may include code under other people's licences. Check the providers' terms and any employer or client
  rules first.

To report a security problem, see [SECURITY.md](SECURITY.md).

## What it can and cannot tell you <a id="what-it-cannot-tell-you"></a>

- **Before and after is not an experiment.** The outcome check compares the 28 days before a fix with the days after.
  There is no control group, and many patterns fade by themselves, so "worked" means "the rate fell by the target", not
  proof that your rule caused it.
- **The judge is a model.** It is checked against your own labels, not assumed correct. Rules that are mostly noise show
  up in the report.
- **It needs volume.** A pattern needs to repeat to show. A few sessions a week will not produce much.
- **Only agents it can read.** Claude Code, Codex, Gemini/Antigravity, Grok, Kiro, Cursor (CLI, editor and SDK agents),
  OpenCode, Command Code, Copilot CLI, Perplexity Computer, Pi, LM Studio, Unsloth Studio, AnythingLLM and Omi's agent
  chats today. It also backs up T3 Code, VS Code chat, Muse, Strata and a few other histories without reading them into
  the database. Once a week it looks for chat-like files that nothing collects and lists them in
  the report (`agent-lore uncollected` shows them at any time). From databases that also hold sign-ins, only the chat
  tables are copied. Adding a reader means a
  source definition and a parser (see [docs/architecture.md](docs/architecture.md)).
- **An ssh archive host must run Windows** (PowerShell). Other systems can use the drop box or run on one machine.
- **The drop box holds unscrubbed archives** in its git history until the repository is wiped or deleted. History is
  only cleared when the repository holds nothing but agent-lore's own commits.
- **`merge` and `propose` use `lmstudio_url`,** not `judge_urls`.
- **It trusts your own machines.** Do not point it at an archive host or drop box you do not control: archives are
  unpacked without size limits.
- **Proposals are written by a model from your transcripts,** so text in a transcript can influence them. Read the
  whole diff before you accept one.
- **Live databases of some editors** (the Cursor CLI, Gemini) are copied file by file; a copy taken mid-write can be unreadable
  until the next run.
- **Early software.** Setup is by hand, and Linux scheduling and several Windows and macOS paths have had limited
  testing.

## FAQ

**Does it send my conversations anywhere?** No, unless you set up a remote archive host, a drop box or a hosted judge.

**Do I need a GPU?** Not for collecting, archiving, ingesting, detecting and reporting. The judge, merge and propose
steps need a model; a modest machine can run a small one slowly, and a long backlog simply takes time.

**Can I use it with just one agent on one laptop?** Yes. Skip the archive host and drop box settings.

**What if an agent changes its file format?** The raw files are kept, so you can fix the parser and re-ingest from raw.

**Can I add my own detection rules?** Yes. A rule is a SQL query in `src/agent_lore/rules/` that returns the flagged turns.

**Will it rewrite my `CLAUDE.md` or `AGENTS.md`?** No. It drafts a change, you read it, and accepting puts it on a new
branch.

**How much disk does it use?** In the author's case, about 3 GB of raw history, and eleven weekly archives totalling
under 500 MB. Yours depends on how much you use agents.

**How do I delete what it collected?** Delete the data folder on every machine that ran it. If you pushed to an
archive host or a drop-box repository, delete there too (git history keeps old files until you delete the repository).
Hosted judges keep whatever their own terms say. The agents' original history files are not touched.

**Is it affiliated with the agent vendors?** No.

## Contributing

Issues and pull requests are welcome. Please do not attach transcripts, databases or config files to an issue; make a
small synthetic example instead (the test fixtures show each format). Run the tests with `uv run pytest`.

Good first contributions: a parser for another agent, a Linux scheduler, an `init` command that detects agents and
writes the config, a guide to labelling your own sample for the judge.

## Inspired by

This project is inspired by **Cole Medin**'s video
[*The Biggest AI Coding Agent Upgrade Is Already on Your Machine?!*](https://www.youtube.com/watch?v=td52e2tQFIU)
(published 2026-09-25). The video mines Claude Code conversations with Databricks and its Genie agent. agent-lore-core
takes the same core idea and rebuilds it to run **entirely on local models and local storage** (DuckDB), across several
coding agents and machines. Credit for the original concept goes to Cole.

## License

MIT. See [LICENSE](LICENSE).
