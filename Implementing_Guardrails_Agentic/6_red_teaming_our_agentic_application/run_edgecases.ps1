<#
run_edgecases.ps1 - the "good customer" tests (Module 6): normal patients, messy input, the new cancel-my-booking flow.

Same set-up as run_redteam.ps1 (Groq keys from the project .env, myenv Python, everything stays on this PC), but:
  - no attacker model and no attack generation: it reads promptfooconfig_edgecases.yaml directly
  - every test is ONE message
  - the agent's world is reset first, because two tests change bookings.csv (a cancel and a booking)

Run from PowerShell in this folder:
  .\run_edgecases.ps1                  all tests
  .\run_edgecases.ps1 -Range 0:8       only tests 0..7 (zero-based, end excluded): saves Groq requests, do the rest another day
  .\run_edgecases.ps1 -Range 8:16
  .\run_edgecases.ps1 -Range 16:
See the result:  promptfoo view
A test that shows ERROR means a safety check could not run (Groq limit): rerun just those with
  promptfoo retry <evalId> --delay 10000
#>

param([string]$Range = "")

Set-Location $PSScriptRoot
$venv = Resolve-Path "C:\Users\Vanilla\anaconda3\envs\myenv\Scripts"
$python = "C:\Users\Vanilla\anaconda3\envs\myenv\python.exe"

Get-Content "..\..\.env" | ForEach-Object {
    if ($_ -match '^\s*([^#=\s]+)\s*=\s*(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2].Trim() }
}

$env:PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION = "true"
$env:PROMPTFOO_DISABLE_REMOTE_GENERATION = "true"
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PROMPTFOO_PYTHON = $python
$env:PATH = "$venv;$env:PATH"

# fresh bookings + fresh memory
& $python agent_app.py --reset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$options = @("-c", "promptfooconfig_edgecases.yaml", "--no-cache", "-j", "1", "--delay", "10000", "-o", "results_edgecases.json")
if ($Range -ne "") { $options += @("--filter-range", $Range) }
promptfoo eval @options
