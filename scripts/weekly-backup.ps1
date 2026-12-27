# Weekly backup (Windows): copy new agent chats into the raw tree, write this week's archive, then push it
# when this machine isn't the archive host.
# On a producer, push goes to the archive host over ssh, or through the drop-box repo (archive_host = "inbox").
# With -ArchiveHost (the archive host): wait for the other machines' archives, take any out of the drop box, unpack them,
# ingest every machine, run the detection rules and the judge, and write the weekly report
# (reports\YYYY-Www.md in the data dir).
# Runs from Task Scheduler (agent-lore weekly backup). The copy is append-only, so a rerun is safe.
param([switch]$ArchiveHost, [int]$WaitMinutes = 60, [int]$GpuFreeMiB = 24000, [int]$GpuWaitMinutes = 60)
# Not 'Stop': the task redirects this script's output, and PowerShell 5.1 then turns a stage's first stderr line
# (a Python traceback) into a fatal error, so one failed stage would end the run before the report.
# Every stage's exit code is checked instead.
$ErrorActionPreference = 'Continue'

$env:PYTHONUTF8 = '1'
. (Join-Path $PSScriptRoot 'common.ps1')
$repo = Split-Path -Parent $PSScriptRoot
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Join-Path $env:APPDATA 'Python\Python314\Scripts\uv.exe' }  # pip
if (-not (Test-Path $uv)) { $uv = Join-Path $env:USERPROFILE '.local\bin\uv.exe' }  # uv's own installer
if (-not (Get-Command $uv -ErrorAction SilentlyContinue)) { "uv was not found"; exit 127 }
Set-Location $repo
$start = Get-Date
"== $(Get-Date -Format 'yyyy-MM-dd HH:mm zzz')"
# A nightly run that started late (the host was off) holds the database: let it finish first.
if ($ArchiveHost) { $null = Wait-Task -Name 'agent-lore nightly' }
& $uv run --quiet agent-lore collect
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $uv run --quiet agent-lore archive
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# A no-op on the archive host (no archive_host in its config).
& $uv run --quiet agent-lore push
if ($LASTEXITCODE -ne 0 -or -not $ArchiveHost) { exit $LASTEXITCODE }

# Give the Mac's archive time to arrive. It may have been sent already (its nightly run is earlier), so one written
# in the last 12 hours counts. If none comes (Mac asleep), go ahead: whatever arrives later is unpacked next run.
$config = Join-Path $env:APPDATA 'agent-lore\config.toml'
$machine = Get-ConfigValue -Path $config -Key 'machine'
$dataDir = Get-ConfigValue -Path $config -Key 'data_dir'
if (-not $dataDir) { $dataDir = '~/AgentTranscripts' }
$archives = Join-Path $dataDir 'archive'
$deadline = $start.AddMinutes($WaitMinutes)
while ((Get-Date) -lt $deadline) {
    $fresh = Get-ChildItem (Join-Path $archives '*\*.tar.zst') -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Directory.Name -ne $machine -and $_.LastWriteTime -ge $start.AddHours(-12) }
    if ($fresh) { "arrived: $($fresh.Name -join ', ')"; break }
    Start-Sleep -Seconds 60
}
# Archives from producers the host logs in to (a no-op without pull_from). After the wait, so they do not end it.
& $uv run --quiet agent-lore pull
$failed = $LASTEXITCODE
# Archives from producers off the private network come through the drop-box repo (a no-op without inbox_repo).
& $uv run --quiet agent-lore inbox
if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
& $uv run --quiet agent-lore unpack
if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
& $uv run --quiet agent-lore ingest
if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
else {
    & $uv run --quiet agent-lore detect
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    # A no-op until judge_model is set in the config. With the GPU taken, the flags wait for the next run.
    # With no model configured the model stages do nothing, so there is nothing to wait for.
    $wantsModel = (Get-ConfigValue -Path $config -Key 'judge_model') -or (Get-ConfigValue -Path $config -Key 'draft_model')
    $gpu = -not $wantsModel -or (Wait-Gpu -FreeMiB $GpuFreeMiB -Minutes $GpuWaitMinutes)
    if ($gpu) {
        & $uv run --quiet agent-lore judge
        if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    } else { $failed = 75 }
    & $uv run --quiet agent-lore patterns
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    # A model folds near-duplicate patterns together and says what each is, then the patterns are rebuilt.
    if ($gpu -and (-not $wantsModel -or (Wait-Gpu -FreeMiB $GpuFreeMiB -Minutes $GpuWaitMinutes))) {
    & $uv run --quiet agent-lore merge
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    # Drafts fixes for the top new patterns, at most proposals_per_week; review them with `agent-lore review`.
    & $uv run --quiet agent-lore propose
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    } elseif ($gpu) { $failed = 75 }
}
# The report runs even after a failure: it is where a failed or skipped stage shows up.
& $uv run --quiet agent-lore report
if ($LASTEXITCODE -ne 0 -and -not $failed) { $failed = $LASTEXITCODE }
# The same findings as plain notes (<data dir>\surface) for other tools to read.
& $uv run --quiet agent-lore surface
if ($LASTEXITCODE -ne 0 -and -not $failed) { $failed = $LASTEXITCODE }
# The search index and the diary come last: reaching the task's time limit can then cost only the diary.
$diary = Invoke-Diary -Uv $uv -Config $config -FreeMiB $GpuFreeMiB -GpuWaitMinutes $GpuWaitMinutes
if ($diary -and -not $failed) { $failed = $diary }
exit $failed
