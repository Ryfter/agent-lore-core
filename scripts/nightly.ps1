# Nightly run on the archive host (Windows): take in what arrived, then write the diary and the search index.
# Runs from Task Scheduler (agent-lore nightly), Sunday and Tuesday to Saturday; on Monday the weekly task does
# the index and diary itself. The Mac's counterpart, nightly.sh, only collects and sends.
# Not 'Stop', for the same reason as weekly-backup.ps1: every stage's exit code is checked instead.
param([int]$GpuFreeMiB = 24000)
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
. (Join-Path $PSScriptRoot 'common.ps1')
$repo = Split-Path -Parent $PSScriptRoot
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Join-Path $env:APPDATA 'Python\Python314\Scripts\uv.exe' }  # pip
if (-not (Test-Path $uv)) { $uv = Join-Path $env:USERPROFILE '.local\bin\uv.exe' }  # uv's own installer
if (-not (Get-Command $uv -ErrorAction SilentlyContinue)) { "uv was not found"; exit 127 }
Set-Location $repo
"== $(Get-Date -Format 'yyyy-MM-dd HH:mm zzz')"
# The weekly run holds the database for hours and ends with the same index and diary.
$weekly = Get-ScheduledTask -TaskName 'agent-lore weekly backup' -ErrorAction SilentlyContinue
if ($weekly -and $weekly.State -eq 'Running') { "the weekly run is going: skipping tonight"; exit 0 }

$failed = 0
foreach ($stage in 'collect', 'pull', 'inbox', 'unpack', 'ingest', 'usage') {
    & $uv run --quiet agent-lore $stage
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
}
$diary = Invoke-Diary -Uv $uv -Config (Join-Path $env:APPDATA 'agent-lore\config.toml') -FreeMiB $GpuFreeMiB
if ($diary) { $failed = $diary }
exit $failed
