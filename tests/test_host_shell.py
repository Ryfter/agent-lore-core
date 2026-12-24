"""PowerShell that runs on the archive host. Skipped where no PowerShell is installed."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_lore.remote import _script

COMMON = Path(__file__).resolve().parents[1] / "scripts" / "common.ps1"
SHELL = shutil.which("powershell") or shutil.which("pwsh")
pytestmark = pytest.mark.skipif(not SHELL, reason="no PowerShell")


def _ps(script, env=None):
    return subprocess.run([SHELL, "-NoProfile", "-NonInteractive", "-Command", script], env=env,
                          capture_output=True, text=True, timeout=120)


def test_search_fails_loudly_when_uv_is_missing_on_the_host(tmp_path):
    env = {**os.environ, "PATH": str(tmp_path), "APPDATA": str(tmp_path), "USERPROFILE": str(tmp_path)}
    done = _ps(_script(str(tmp_path)), env)
    assert done.returncode != 0
    assert "uv was not found" in done.stderr


@pytest.mark.parametrize("states, expected", [("Ready", "True"), ("Running,Ready", "True"),
                                              ("Running,Running", "False")])
def test_waiting_for_another_task(states, expected):
    # Get-ScheduledTask is replaced by a function that hands out one state per call.
    wanted = ",".join(f"'{state}'" for state in states.split(","))
    done = _ps(f"""
        . '{COMMON}'
        $script:states = @({wanted}); $script:i = 0
        function Get-ScheduledTask {{
            $s = $script:states[[Math]::Min($script:i, $script:states.Count - 1)]; $script:i++
            [pscustomobject]@{{ State = $s }}
        }}
        function Start-Sleep {{ if ($script:i -ge $script:states.Count) {{ $script:late = $true }} }}
        function Get-Date {{ if ($script:late) {{ [datetime]'2100-01-01' }} else {{ [datetime]'2000-01-01' }} }}
        Wait-Task -Name 'agent-lore nightly' -Minutes 5
    """)
    assert done.stdout.strip().splitlines()[-1] == expected, done.stdout + done.stderr
