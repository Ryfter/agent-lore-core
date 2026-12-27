# A Windows producer the archive host fetches from (its `pull_from`): copy new chats and pack this week's archive.
# It sends nothing and holds no login to the host. Run it from Task Scheduler.
# Not 'Stop', for the same reason as weekly-backup.ps1: every stage's exit code is checked instead.
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$repo = Split-Path -Parent $PSScriptRoot
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) { $uv = Join-Path $env:USERPROFILE '.local\bin\uv.exe' }  # uv's own installer
if (-not (Get-Command $uv -ErrorAction SilentlyContinue)) { "uv was not found"; exit 127 }
Set-Location $repo
"== $(Get-Date -Format 'yyyy-MM-dd HH:mm zzz')"
$failed = 0
foreach ($stage in 'collect', 'archive', 'usage') {
    & $uv run --quiet agent-lore $stage
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
}
exit $failed
