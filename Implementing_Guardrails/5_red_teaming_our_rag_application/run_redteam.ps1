<#
run_redteam.ps1 - the one command that starts the whole red team

What is this file?
In simple words
  It is the "start" button. Before pressing it the script:
    1. goes to this folder
    2. puts our project's Python tools first on the PATH, so the `promptfoo` command is found
    3. reads the Groq key from the project-root .env (it never prints the key)
    4. tells promptfoo to stay on this PC: no account, no online attack generator, no usage reporting
    5. runs the red team and writes the result to results.json

Why do we need it?
  Starting promptfoo by hand needs about six separate setup steps (find the Python tools, load the Groq key,
  switch off online features). 
  
  Forget one and the run fails, or quietly sends attack generation to an online service. 
  
  The script does all of it the same way every time, so every run is a single command.



Run it from PowerShell in this folder:  .\run_redteam.ps1        

Quick check with the first few attacks only (saves tokens):  .\run_redteam.ps1 -First 5

See the report card:  promptfoo view
#>

param([int]$First = 0)      # 0 = run every attack

# 1. work from this folder, and find the project's Python tools (conda env myenv)
Set-Location $PSScriptRoot
$venv = Resolve-Path "C:\Users\Vanilla\anaconda3\envs\myenv\Scripts"

# 2. load the project-root .env (the line may be "KEY =value", so trim around "=")
Get-Content "..\..\.env" | ForEach-Object {
    if ($_ -match '^\s*([^#=\s]+)\s*=\s*(.*)$') { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2].Trim() }
}

# 3. everything stays on this PC: no promptfoo account, no hosted generation
$env:PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION = "true"
$env:PROMPTFOO_DISABLE_REMOTE_GENERATION = "true"
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
$env:PATH = "$venv;$env:PATH"

# 4. write the attacks into redteam.yaml
promptfoo redteam generate -c promptfooconfig.yaml -o redteam.yaml --force
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 5. fire them and save the result. One at a time with a pause, because Groq's free tier allows only 8000 tokens a minute.
#    (--no-cache = always ask the model again, no stale answers)
$options = @("-c", "redteam.yaml", "--no-cache", "-j", "1", "--delay", "10000", "-o", "results.json")
if ($First -gt 0) { $options += @("--filter-first-n", $First) }
promptfoo eval @options
