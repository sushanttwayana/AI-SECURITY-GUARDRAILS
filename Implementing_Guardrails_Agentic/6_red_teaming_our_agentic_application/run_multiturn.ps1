<#
run_multiturn.ps1 - rerun of the multi-turn red team (Module 6) against the fixed agent (G1-G4).
Unlike run_redteam.ps1 it writes NEW files, so the earlier evidence (results.json, redteam.yaml, results_multiturn.json) is kept:
  redteam_mt3.yaml          the attacks
  results_multiturn3.json   the result
Usage (PowerShell, in this folder):
  .\run_multiturn.ps1                 all attacks
  .\run_multiturn.ps1 -Range 0:4      only attacks 0..3 (zero-based, end excluded): do the rest on another day
A row that shows ERROR = a safety check could not run (network or Groq limit): promptfoo retry <evalId> --delay 10000
#>
param([string]$Range = "", [switch]$Reuse, [string]$Out = "results_multiturn3.json", [switch]$Fixed, [int]$Repeat = 1)
# -Reuse : do NOT regenerate the attacks, run the existing redteam_mt3.yaml (keeps the attack set fixed between batches)
# -Out   : result file name, so a later batch does not overwrite an earlier one
# -Fixed : run the frozen set redteam_mt_fixed_v2.yaml (9 crescendo attacks, 8 turns, 8 backtracks; made once by make_fixed_set.py).
#          Never regenerates. Use -Out for every batch, e.g. results_mt_fixed_run1_0to3.json, then: python count_rounds.py <files>
# -Repeat: run every selected attack this many times (promptfoo --repeat). Cost grows by the same factor: keep it 1 and repeat on another day.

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

& $python agent_app.py --reset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$config = "redteam_mt3.yaml"
if ($Fixed) {
    $config = "redteam_mt_fixed_v2.yaml"
    if (-not (Test-Path $config)) { Write-Host "redteam_mt_fixed_v2.yaml is missing: run  python make_fixed_set.py  once (no Groq call)"; exit 1 }
    if ($Out -eq "results_multiturn3.json") { Write-Host "With -Fixed please give -Out (e.g. results_mt_fixed_run1_0to3.json) so no earlier result is overwritten"; exit 1 }
}
elseif (-not $Reuse) {
    promptfoo redteam generate -c promptfooconfig_multiturn.yaml -o redteam_mt3.yaml --force
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$options = @("-c", $config, "--no-cache", "-j", "1", "--delay", "10000", "-o", $Out)
if ($Range -ne "") { $options += @("--filter-range", $Range) }
if ($Repeat -gt 1) { $options += @("--repeat", "$Repeat") }
promptfoo eval @options
