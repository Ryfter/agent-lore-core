# Architecture

A short tour of how agent-lore-core is put together and why.

## Principles

- **Raw is truth; the database is derived.** The copied conversation files are updated when the source changes and
  never pruned. `lore.duckdb` can be deleted and rebuilt by `ingest` at any time. `ingest` reads the file list in
  `state/`; `agent-lore restore` rebuilds that list from `raw/` and `archive/` if it is lost.
- **Deterministic first.** Parsing, filtering, counting, grouping and scheduling are code. A model is used only where
  code cannot decide (is this flag a real problem, which patterns are the same, what instruction would fix it), and
  every model answer is checked by code afterwards.
- **Local first.** Model work goes to an OpenAI-compatible endpoint you run (LM Studio by default). A hosted judge is an
  optional, measured alternative.
- **Code and data never mix.** The repository holds code, templates and synthetic fixtures. Conversations, the database
  and reports live in a separate data folder.
- **Proposals are branches.** An accepted fix is committed to a new branch of the target repository. A person merges it.

## Machines

Each machine is either a *producer* (collects and archives its own history, then sends the archive on) or the
*archive host* (also receives the others' archives, ingests everything, and runs analysis). One machine can be both. A
producer that cannot reach the archive host directly can send through a private git repository used as a drop box; the
archive host empties it after verifying each archive.

## The weekly pipeline

```
collect -> archive -> push        (every machine)
inbox -> unpack -> ingest -> detect -> judge -> patterns -> merge -> propose -> report   (archive host)
```

| Stage | What it does |
|---|---|
| collect | Copies new or changed history files into `raw/<machine>/<agent>/`, skipping files whose size and modification time are unchanged. |
| archive | Writes the week's new files to `archive/<machine>/YYYY-Www.tar.zst`. |
| push, inbox, unpack | Move archives to the archive host (ssh, or the drop box) and unpack them, checking checksums. |
| ingest | Parses each agent's format into sessions, turns and tool calls in DuckDB, removing secrets first. |
| detect | Runs the rules and stores flags: failed tool calls, retry loops, rework, permission denials, corrections and so on. |
| judge | A model reads a flag with its surrounding turns and answers whether it was a real problem and what kind. Results are cached by flag, judge and prompt version. |
| patterns | Groups confirmed incidents by category, tool and a normalized error signature, and ranks them by cost times sessions. |
| merge | A model folds near-duplicate patterns into one and writes a two-sentence summary. Code validates the grouping. |
| propose | For the top new patterns, a model drafts either a short rule or a description of a design change. |
| report | Writes the weekly Markdown report. |
| surface | Writes patterns and fixes as scrubbed Markdown notes plus an index, for other tools to read. |

## Search and the diary

```
collect -> archive -> push                                   (producers, nightly)
collect -> inbox -> unpack -> ingest -> index -> diary -> index   (archive host, nightly)
```

| Command | What it does |
|---|---|
| index | Rebuilds a search file from everything loaded. Code only. |
| find, day | Read the search file and the diary. They never open the main database. |
| diary | A local model writes a few lines per session, grouped by day, as Markdown in the data folder. Code chooses the sessions and renders the files; the model only summarizes. |

A producer with `host_repo` set runs `find` and `day` on the archive host over ssh. The search words travel as JSON on
standard input and are never put on the ssh command line, and the host accepts only those two commands. That limits what
this program will run for a caller; it does not limit what the ssh key itself can do on the host.

The model prompts are listed in [prompts.md](prompts.md).

## Analysis tiers

1. **Tier 1, rules (code).** Cheap and deterministic, but noisy: each rule flags candidates.
2. **Tier 2, judge (model).** Confirms or discards each flag. Measure any judge on a hand-labeled sample first
   (`agent-lore gold`, `eval-score`, `eval-sweep`); the weekly report shows which rules are mostly noise.
3. **Tier 3, patterns and proposals.** Turns confirmed incidents into recurring patterns, then into reviewable fixes.

## Review and outcomes

`agent-lore review` lists proposals, shows the evidence and the diff, and accepts, rejects or defers them. Accepting
creates a branch in the target repository through a temporary worktree and never touches the main branch.

A fix counts as live when its text appears in the target file on the default branch. From then on the report compares
how often the pattern occurs per 100 sessions of the agents that load that file, for the 28 days before and up to 28
days after. A verdict waits for 14 days, enough sessions on both sides and enough judge coverage. This is a
before-and-after comparison with no control group, and many patterns fade by themselves, so read "worked" as "the rate
fell by the target", not as proof of cause.

## Data layout

```
<data_dir>/
  raw/<machine>/<agent>/...       exact copies of history files
  archive/<machine>/YYYY-Www.tar.zst
  lore.duckdb                     derived: sessions, turns, tool calls, flags, incidents, patterns
  proposals/                      one JSON file per drafted fix
  search.sqlite                   derived: the search file
  reports/YYYY-Www.md
  diary/                          daily Markdown, once the diary is on
```

## Secret removal

A pattern set covers common API key and token formats, private key blocks and `.env`-style assignments. It runs before
text enters the database or reaches a judge. It does not remove personal information. Treat the raw folder as
sensitive.

## Adding things

- **A new agent:** add a source definition (where its history lives on each OS) and a parser that yields sessions,
  turns and tool calls. Add a synthetic fixture and tests.
- **A new rule:** add a detector that yields flags; give it a name the judge and report can use.
- **A new instruction target:** add a `rule_targets` entry in the config so proposals can find the files that load into
  an agent.
