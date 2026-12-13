# Weekly backup (Windows): copy new agent chats into the raw tree, write this week's archive, then push it
# when this machine isn't the archive host.
# On a producer, push goes to the archive host over ssh, or through the drop-box repo (archive_host = "inbox").
# With -ArchiveHost (the archive host): wait for the other machines' archives, take any out of the drop box, unpack them,
# ingest every machine, run the detection rules and the judge, and write the weekly report
# (reports\YYYY-Www.md in the data dir).
# Runs from Task Scheduler (agent-lore weekly backup). The copy is append-only, so a rerun is safe.
param([switch]$ArchiveHost, [int]$WaitMinutes = 60)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Join-Path $env:APPDATA 'Python\Python314\Scripts\uv.exe' }
Set-Location $repo
$start = Get-Date
"== $(Get-Date -Format 'yyyy-MM-dd HH:mm zzz')"
& $uv run --quiet agent-lore collect
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $uv run --quiet agent-lore archive
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# A no-op on the archive host (no archive_host in its config).
& $uv run --quiet agent-lore push
if ($LASTEXITCODE -ne 0 -or -not $ArchiveHost) { exit $LASTEXITCODE }

# The Mac runs at the same time, so give its archive time to arrive. If it doesn't (Mac asleep),
# go ahead: whatever arrives later is unpacked next week.
$config = Join-Path $env:APPDATA 'agent-lore\config.toml'
function Get-ConfigValue($key) {
    $line = Get-Content $config | Select-String "^$key\s*=" | Select-Object -First 1
    (($line.Line -replace "^$key\s*=\s*", '') -replace '\s+#.*$', '').Trim().Trim("'", '"')
}
$machine = Get-ConfigValue 'machine'
$dataDir = Get-ConfigValue 'data_dir'
$archives = Join-Path $dataDir 'archive'
$deadline = $start.AddMinutes($WaitMinutes)
while ((Get-Date) -lt $deadline) {
    $fresh = Get-ChildItem (Join-Path $archives '*\*.tar.zst') -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Directory.Name -ne $machine -and $_.LastWriteTime -ge $start }
    if ($fresh) { "arrived: $($fresh.Name -join ', ')"; break }
    Start-Sleep -Seconds 60
}
# Archives from producers off the private network come through the drop-box repo (a no-op without inbox_repo).
& $uv run --quiet agent-lore inbox
$failed = $LASTEXITCODE
& $uv run --quiet agent-lore unpack
if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
& $uv run --quiet agent-lore ingest
if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
else {
    & $uv run --quiet agent-lore detect
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    # A no-op until judge_model is set in the config.
    & $uv run --quiet agent-lore judge
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    & $uv run --quiet agent-lore patterns
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    # A model folds near-duplicate patterns together and says what each is, then the patterns are rebuilt.
    & $uv run --quiet agent-lore merge
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    # Drafts fixes for the top new patterns, at most proposals_per_week; review them with `agent-lore review`.
    & $uv run --quiet agent-lore propose
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
}
# The report runs even after a failure: it is where a failed or skipped stage shows up.
& $uv run --quiet agent-lore report
if ($LASTEXITCODE -ne 0 -and -not $failed) { $failed = $LASTEXITCODE }
# The same findings as plain notes (<data dir>\surface) for other tools to read.
& $uv run --quiet agent-lore surface
if ($LASTEXITCODE -ne 0 -and -not $failed) { $failed = $LASTEXITCODE }
exit $failed
