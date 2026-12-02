# Installs Ratatosk on Windows from this folder: a virtualenv, the llama.cpp engine, and (if you want) a hidden background run.
# Usage: right-click > Run with PowerShell, or:  powershell -ExecutionPolicy Bypass -File install.ps1
# The engine goes to %USERPROFILE%\ratatosk\engine (what Ratatosk looks for); set $env:RATATOSK_ENGINE to move it.
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$engine = if ($env:RATATOSK_ENGINE) { $env:RATATOSK_ENGINE } else { Join-Path $env:USERPROFILE "ratatosk\engine" }
function Ask($q) { (Read-Host "$q [y/N]") -match "^[Yy]" }

$py = (Get-Command py -ErrorAction SilentlyContinue), (Get-Command python -ErrorAction SilentlyContinue) | Where-Object { $_ } | Select-Object -First 1
if (-not $py) { throw "Python 3.11 or newer is needed: https://www.python.org/downloads/ (tick 'Add python.exe to PATH')" }
$pyexe = $py.Name   # the plain name, not the full path: the Store alias can drop arguments when called by path
$base = @(if ($py.Name -eq "py.exe") { "-3" })
& $pyexe @base -c "import sys; sys.exit(sys.version_info < (3, 11))"
if ($LASTEXITCODE) { throw "Python 3.11 or newer is needed" }

$venvPy = Join-Path $here "venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) { & $pyexe @base -m venv (Join-Path $here "venv") }
& $venvPy -m pip install -q "$here[tray]"
if (Test-Path (Join-Path $engine "backend\llama-server.exe")) { Write-Host "engine already in $engine\backend (delete that folder to fetch a newer one)" }
else { & $venvPy (Join-Path $here "scripts\get_engine.py") $engine }

$cmdline = "-m ratatosk --config `"$(Join-Path $here 'data\settings.json')`""
$pyw = Join-Path $here "venv\Scripts\pythonw.exe"   # pythonw has no console window
$hidden = Ask "Run Ratatosk hidden in the background (no window)?"
$boot = Ask "Start it when you log in to Windows?"
$exe = if ($hidden) { $pyw } else { $venvPy }
Unregister-ScheduledTask -TaskName Ratatosk -Confirm:$false -ErrorAction SilentlyContinue
if ($boot) {
  $action = New-ScheduledTaskAction -Execute $exe -Argument $cmdline -WorkingDirectory $here
  $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
  Register-ScheduledTask -TaskName Ratatosk -Action $action -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME) -Settings $settings | Out-Null
  Start-ScheduledTask -TaskName Ratatosk
  Write-Host "Ratatosk starts at every login. Open http://localhost:5960   (remove it: Unregister-ScheduledTask Ratatosk)"
} elseif ($hidden) {
  Start-Process -FilePath $exe -ArgumentList $cmdline -WorkingDirectory $here -WindowStyle Hidden
  Write-Host "Running hidden. Open http://localhost:5960   (stop it: Stop-Process -Name pythonw)"
} else {
  Write-Host "Starting in this window; Ctrl+C stops it. Open http://localhost:5960"
  Set-Location $here; & $venvPy -m ratatosk --config "data\settings.json"
}
