# Windows entry points (the Makefile needs make and a Unix shell).
# Usage: .\dev.ps1 install | test | test-fast | lint | serve | web | demo
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("install", "test", "test-fast", "lint", "serve", "web", "demo")]
    [string]$Command,
    [int]$ApiPort = 8000
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"

# A terminal opened before FFmpeg was installed does not have it on PATH yet.
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    $env:Path += ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}

Push-Location $Root
try {
    switch ($Command) {
        "install" {
            if (-not (Test-Path $Python)) { Invoke-Checked "uv" @("venv", "--python", "3.13", ".venv") }
            Invoke-Checked "uv" @("pip", "install", "--python", $Python, "--torch-backend=auto",
                "-r", "requirements.lock", "-e", ".[ssl,serve,dev]")
            Push-Location web
            try { Invoke-Checked "npm.cmd" @("ci") } finally { Pop-Location }
        }
        "test" { Invoke-Checked $Python @("-m", "pytest") }
        "test-fast" { Invoke-Checked $Python @("-m", "pytest", "-m", "not slow") }
        "lint" {
            Invoke-Checked $Python @("-m", "ruff", "check", "src", "tests", "scripts")
            Invoke-Checked $Python @("-m", "mypy")
        }
        "serve" {
            $env:VF_EMBEDDED_WORKER = "1"
            Invoke-Checked $Python @("-m", "vf.cli", "serve", "--port", "$ApiPort")
        }
        "web" {
            $env:VF_API_BASE = "http://127.0.0.1:$ApiPort"
            Push-Location web
            try { Invoke-Checked "npm.cmd" @("run", "dev") } finally { Pop-Location }
        }
        "demo" {
            # API and web app in two new windows. Close the windows to stop them.
            foreach ($part in "serve", "web") {
                Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File",
                    "`"$PSCommandPath`"", $part, "-ApiPort", $ApiPort
            }
            Write-Host "Starting. Open http://localhost:3000 when both windows are ready."
        }
    }
}
finally { Pop-Location }
