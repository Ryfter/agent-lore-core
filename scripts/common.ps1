# Shared by the host's weekly and nightly scripts (dot-sourced): one copy of the task and GPU waits, the config
# reader and the diary stage.

# Wait for a scheduled task to stop running. $false when it is still going after the wait.
function Wait-Task {
    param([string]$Name, [int]$Minutes = 240)
    $until = (Get-Date).AddMinutes($Minutes)
    while ($true) {
        $task = Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
        if (-not $task -or $task.State -ne 'Running') { return $true }
        if ((Get-Date) -ge $until) {
            Write-Host "'$Name' is still running: going ahead"
            return $false
        }
        Start-Sleep -Seconds 60
    }
}

# The models need most of the card. Loaded on top of another job's model they run at a few tokens a second and
# every request times out, so wait for the memory to be free. No answer from nvidia-smi counts as free.
function Wait-Gpu {
    param([int]$FreeMiB = 24000, [int]$Minutes = 60)
    # An unset threshold must never read as "free" (in Windows PowerShell 5.1, 0 -ge $null is true).
    if ($FreeMiB -le 0) { $FreeMiB = 24000 }
    $until = (Get-Date).AddMinutes($Minutes)
    while ($true) {
        $free = 0
        try { $out = & nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits } catch { return $true }
        if (-not [int]::TryParse("$(@($out)[0])".Trim(), [ref]$free) -or $free -ge $FreeMiB) { return $true }
        if ((Get-Date) -ge $until) {
            Write-Host "GPU busy ($free MiB free, need $FreeMiB): skipping the model stages"
            return $false
        }
        Start-Sleep -Seconds 60
    }
}

# A top-level `key = value` line of the config, unquoted; empty when absent.
function Get-ConfigValue {
    param([string]$Path, [string]$Key)
    $line = Get-Content -Encoding UTF8 $Path | Select-String "^$Key\s*=" | Select-Object -First 1
    (($line.Line -replace "^$Key\s*=\s*", '') -replace '\s+#.*$', '').Trim().Trim("'", '"')
}

# The search index, then (once diary_enabled) the diary and the index again so it holds the new summaries.
# Returns the last failing exit code, 75 for a busy GPU, else 0. Stage output goes through Write-Host: piped
# nowhere it would become part of the return value, and Out-Host would bypass the task's *>> log.
function Invoke-Diary {
    param([string]$Uv, [string]$Config, [int]$FreeMiB = 24000, [int]$GpuWaitMinutes = 60)
    $failed = 0
    & $Uv run --quiet agent-lore index | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
    if ((Get-ConfigValue -Path $Config -Key 'diary_enabled') -eq 'true') {
        if (Wait-Gpu -FreeMiB $FreeMiB -Minutes $GpuWaitMinutes) {
            & $Uv run --quiet agent-lore diary --scheduled | ForEach-Object { Write-Host $_ }
            if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
            & $Uv run --quiet agent-lore index | ForEach-Object { Write-Host $_ }
            if ($LASTEXITCODE -ne 0) { $failed = $LASTEXITCODE }
        } else { $failed = 75 }
    }
    return $failed
}
