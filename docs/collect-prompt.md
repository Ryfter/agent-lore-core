# Collect-your-chats prompt

A prompt you can give to someone else's coding agent (Claude Code, Codex, Gemini, Cursor, anything that can run
commands) so it finds the agent conversation history on their computer, copies it, removes secrets, and packs it into
one archive that **they** decide what to do with. It works on Windows, macOS and Linux. It never sends anything
anywhere.

Replace `<WHERE TO SEND IT>` at the end with your own instructions (or delete that line). The source locations come from
agent-lore's reader list as of 2026-11-06; agents change their storage, so the prompt tells the agent to report what it
does not recognize instead of guessing.

---

````text
I would like your help collecting my coding-agent conversation history from this computer into one archive. Work
step by step, tell me what you find before you copy anything, and stop to ask whenever a step says to.

GROUND RULES
- Read-only on the originals. Never edit, move or delete anything in the agents' own folders.
- No network. Do not upload, email, sync or commit anything. The only thing you create is one new output folder.
- No admin rights. Do not use sudo or an elevated prompt. If something is locked or needs them, skip it and say so.
- Do not print secrets or conversation contents to the screen. Show counts, sizes and file names only.
- Ask me before anything over 2 GB, and before including anything you are not sure is a coding-agent chat.
- If something unexpected happens, stop and tell me what you saw instead of working around it.

STEP 0. THE COMPUTER
Find out the operating system (Windows, macOS or Linux), my home folder, and whether Python 3 is available. Use
PowerShell on Windows and a POSIX shell elsewhere. If Python 3 is present, write the helper scripts in it (pathlib works
the same on all three systems). If not, do the same work with shell tools. Keep your scripts in a temporary folder, not in
any of the folders you are copying from. Ask me where to put the output folder (suggest a new folder named
agent-chats-<today's date> in my home folder) and what short label to use for this computer (do not use my real name or
the computer's network name unless I say so).

STEP 1. FIND THE HISTORY (look only, do not copy yet)
Never follow a symbolic link or Windows reparse point: skip it, and skip any file whose resolved path is not inside
the folder you were listing. Check these locations. "~" is my home folder. A location that does not exist is normal; skip it.

Same on all three systems:
- Claude Code: ~/.claude/projects  (files: **/*.jsonl). Also check the CLAUDE_CONFIG_DIR environment variable.
- Codex CLI: ~/.codex/sessions and ~/.codex/archived_sessions  (**/*.jsonl). Also check CODEX_HOME.
- Gemini / Antigravity: ~/.gemini/antigravity-cli, ~/.gemini/antigravity, ~/.gemini/antigravity-ide,
  ~/.gemini/antigravity-backup. Keep: brain/*/.system_generated/logs/transcript*.jsonl,
  brain/*/.system_generated/messages/*.json, brain/*/*.md, brain/*/*.json, history.jsonl, conversations/*.pb,
  conversations/*.db (with any .db-wal and .db-shm next to it), conversation_summaries.db (same), annotations/*.pbtxt,
  implicit/*.pb. Skip chunks, cache, bin, builtin, browser_recordings, click_feedback, .tempmediaStorage, .git and *.lock.
- Grok CLI: ~/.grok  (sessions/**/*.json, *.jsonl, *.log, *.txt, and active_sessions.json). Skip downloads,
  marketplace-cache, web_fetch and *.lock.
- Kiro CLI: ~/.kiro  (sessions/**/*.json and *.jsonl, session-index/**/*.jsonl). Skip crew, extensions, snapshots and *.lock.
- Cursor CLI: ~/.cursor  (chats/**/*.db with .db-wal and .db-shm, chats/**/*.json,
  projects/**/agent-transcripts/**/*.jsonl, acp-sessions/**/*.json). Skip extensions, plugins, node_modules, canvases,
  terminals, agent-tools and *.lock.

Editor storage (VS Code style apps), where <App> is "Cursor" or "Kiro":
- macOS:   ~/Library/Application Support/<App>/User
- Windows: ~/AppData/Roaming/<App>/User
- Linux:   ~/.config/<App>/User
  Cursor: globalStorage/state.vscdb and workspaceStorage/*/state.vscdb and */workspace.json (each .vscdb with its
  -wal and -shm files).
  Kiro:   globalStorage/kiro.kiroagent  (everything except index, .migrations, dev_data and *.lock).

Other agents: if you recognize history from another coding agent on this machine (for example Aider, Cline, Continue,
Windsurf, OpenCode or Copilot chat), do not copy it. List the folder and what it appears to be, and ask me.

When you are done looking, show me a table: agent, folder, number of files, total size, oldest and newest file date.
Then ask which agents and which projects to include, and whether any project must be left out. Wait for my answer.

STEP 2. COPY
For each included source, copy the matching files into <output>/raw/<agent>/<path relative to the source folder>,
keeping the folder structure. Rules:
- A database file and its -wal and -shm companions are copied together, or the copy can be unreadable. If the app is
  running and a file is locked, tell me to close the app and retry; do not force it.
- Copy file timestamps if you can.
- Verify each copy with a SHA-256 comparison with the original. Report any mismatch and stop.
- If the same file can be reached by two paths, copy it once.

STEP 3. REMOVE SECRETS FROM THE COPY (never from the originals)
Go through every text file in <output>/raw and replace secrets with [REDACTED], keeping any key name or prefix that
helps readability. Match at least:
  - private key blocks: -----BEGIN ... PRIVATE KEY----- up to -----END ... PRIVATE KEY-----
  - sk-ant-... , sk-or-v1-... , sk-... (20 or more characters after the prefix; also sk-proj-...)
  - github_pat_... , ghp_/gho_/ghu_/ghs_/ghr_ followed by 30 or more characters
  - AKIA followed by 16 uppercase letters or digits (AWS access keys)
  - xoxa-/xoxb-/xoxp-/xoxr-/xoxs- Slack tokens
  - AIza followed by 30 or more characters (Google API keys)
  - "Bearer " followed by 16 or more token characters
  - lines like NAME=value or NAME: value where NAME contains KEY, TOKEN, SECRET or PASSWORD and the value is 8 or more
    characters (the common .env shape)
Binary and database files (.db, .db-wal, .db-shm, .pb, .vscdb) cannot be scrubbed and may hold passwords or sign-in
tokens (Cursor's state.vscdb does). Before STEP 4, list them, STOP, and ask me which to include. Leave out every one I do
not explicitly approve, and move unapproved ones out of <output>/raw. Count the replacements per agent and show me the counts, never the secrets.
Tell me plainly that this removes secrets but NOT personal information: names, email addresses, company names and the
code itself are still in the files, so I should review before sharing.

STEP 4. PACK
Write <output>/MANIFEST.json: my chosen label, the operating system, today's date, per agent the number of files, total
size and date range, the redaction counts, the list of files left as binary, and a SHA-256 for every file. Write
<output>/README.txt saying in plain words what the archive is, that known secret patterns were removed from text files only (others may
remain, and any approved database file was not scrubbed), that personal information may remain, and the date. Then create ONE archive file next to the folder, agent-chats-<label>-<date>.zip (zip opens on
every system), containing the raw folder, MANIFEST.json and README.txt.

STEP 5. REPORT AND STOP
Tell me: where the archive is, its size, how many files and conversations are in it, what was left out and why, and the
redaction counts. Offer to delete your temporary scripts and the unzipped output folder, and wait for my answer. Do not
send the archive anywhere. What I do with it next is my decision.

<WHERE TO SEND IT: replace this line with your own instructions, or remove it.>
````
