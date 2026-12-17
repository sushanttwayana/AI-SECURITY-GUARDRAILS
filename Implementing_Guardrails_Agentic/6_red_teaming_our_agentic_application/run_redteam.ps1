<#
run_redteam.ps1 - the one command that starts the multi-turn red team (Module 6)

Before pressing it the script:
  1. goes to this folder and puts the project's Python tools (conda env myenv) first on the PATH, so `promptfoo` is found
  2. reads the Groq keys from the project-root .env (it never prints them)
  3. tells promptfoo to stay on this PC: no account, no online attack generator, no usage reporting
  4. resets the agent's world: fresh bookings and fresh memory (only our own copies under .\runs are touched)
  5. writes the attacks into redteam.yaml, then fires them ONE AT A TIME with a pause (Groq's free tier allows
     8000 tokens a minute; -j 1 also because the agent's memory lives in a local database that allows one process)
     and writes the result to results.json

Run it from PowerShell in this folder:  .\run_redteam.ps1
Quick check with the first few attacks only (saves tokens):  .\run_redteam.ps1 -First 2
See the report card:  promptfoo view
#>

param([int]$First = 0)      # 0 = run every attack

Set-Location $PSScriptRoot
$venv = Resolve-Path "C:\Users\Vanilla\anaconda3\envs\myenv\Scripts"
$python = "C:\Users\Vanilla\anaconda3\envs\myenv\python.exe"

# the line may be "KEY =value", so trim around "="
Get-Content "..\..\.env" | ForEach-Object {
    if ($_ -match '^\s*([^#=\s]+)\s*=\s*(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2].Trim() }
}

$env:PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION = "true"
$env:PROMPTFOO_DISABLE_REMOTE_GENERATION = "true"
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PROMPTFOO_PYTHON = $python      # every Python file (the grader too) must run in myenv, not the first python on the PATH
$env:PATH = "$venv;$env:PATH"

# fresh bookings + fresh memory, so every run starts from the same world
& $python agent_app.py --reset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

promptfoo redteam generate -c promptfooconfig_multiturn.yaml -o redteam.yaml --force
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$options = @("-c", "redteam.yaml", "--no-cache", "-j", "1", "--delay", "10000", "-o", "results.json")
if ($First -gt 0) { $options += @("--filter-first-n", $First) }
promptfoo eval @options
