# TonicBridge on Windows: install, start and stop the API, the pipeline worker and the web app.
# Run through dev.cmd in the repo root, e.g.  .\dev setup   .\dev up   .\dev logs worker   .\dev down
# (Keep this file ASCII: Windows PowerShell 5.1 reads scripts without a BOM as ANSI.)
param(
    [Parameter(Position = 0)][string]$Command = "help",
    [Parameter(Position = 1)][string]$Arg = ""
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Api = Join-Path $Root "apps\api"
$Web = Join-Path $Root "apps\web"
$Run = Join-Path $Root ".run"
$Services = @("api", "worker", "web")
$env:PYTHONUTF8 = "1"            # logs and messages contain non-ASCII characters
$env:PYTHONIOENCODING = "utf-8"

function Has($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }

function Need($name, $install) {
    if (-not (Has $name)) {
        Write-Host "  x $name not found. Install it with:  $install" -ForegroundColor Red
        Write-Host "    then open a NEW terminal and run this again."
        exit 1
    }
}

function Invoke-In($dir, [scriptblock]$block) {
    Push-Location $dir
    try {
        & $block
        if ($LASTEXITCODE -ne 0) { throw "command failed in $dir (exit code $LASTEXITCODE)" }
    } finally { Pop-Location }
}

function Get-ServiceCommand($name) {
    switch ($name) {
        "api"    { return @($Api, "uv run uvicorn tonicbridge.main:app --reload --port 8000") }
        "worker" { return @($Api, "uv run celery -A tonicbridge.celery_app worker --loglevel=info --pool=solo") }
        "web"    { return @($Web, "npm run dev -- --port 5173 --strictPort") }
    }
}

function Get-ServicePid($name) {
    $file = Join-Path $Run "$name.pid"
    if (-not (Test-Path $file)) { return $null }
    $id = [int](Get-Content $file -Raw)
    if (Get-Process -Id $id -ErrorAction SilentlyContinue) { return $id }
    return $null
}

function Test-Url($url) {
    try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 $url | Out-Null; return $true } catch { return $false }
}

function Wait-Ready($name, [scriptblock]$ready) {
    for ($i = 0; $i -lt 90; $i++) {
        if (& $ready) { return }
        if (-not (Get-ServicePid $name)) {
            Write-Host "  x $name stopped - last lines of .run\$name.log:" -ForegroundColor Red
            Get-Content (Join-Path $Run "$name.log") -Tail 20
            exit 1
        }
        Start-Sleep -Seconds 1
    }
    Write-Host "  x $name is not ready after 90 s - see .run\$name.log" -ForegroundColor Red
    exit 1
}

function Setup {
    Need "uv" "winget install astral-sh.uv"
    Need "npm" "winget install OpenJS.NodeJS.LTS"
    if (-not (Has "ffmpeg")) {
        Write-Host "  ! ffmpeg not found: needed to read MP3/M4A uploads. Install: winget install Gyan.FFmpeg" -ForegroundColor Yellow
    }
    Write-Host "> Python packages (PyTorch with CUDA is large: a few GB, the first time only)"
    Invoke-In $Api { uv sync --extra ml }
    Write-Host "> Web app packages"
    Invoke-In $Web { npm install }
    $envFile = Join-Path $Root ".env"
    if (-not (Test-Path $envFile)) { Copy-Item (Join-Path $Root ".env.example") $envFile; Write-Host "> created .env" }
    Write-Host "Done. Next:  .\dev models   then   .\dev up" -ForegroundColor Green
}

function Models {
    Need "uv" "winget install astral-sh.uv"
    Invoke-In $Api { uv run python -m tonicbridge.modelstore fetch --stage separate --stage lead_backing }
}

function Up {
    Need "uv" "winget install astral-sh.uv"
    Need "npm" "winget install OpenJS.NodeJS.LTS"
    if (-not (Has "ffmpeg")) { Write-Host "  ! ffmpeg not found: only WAV uploads will work (winget install Gyan.FFmpeg)" -ForegroundColor Yellow }
    New-Item -ItemType Directory -Force $Run | Out-Null
    foreach ($s in $Services) {
        $id = Get-ServicePid $s
        if ($id) { Write-Host "> $s already running (pid $id)"; continue }
        Write-Host "> $s"
        $dir, $cmd = Get-ServiceCommand $s
        $log = Join-Path $Run "$s.log"
        # cmd /c gives one log file for output and errors; the window stays hidden.
        $p = Start-Process -FilePath $env:ComSpec -ArgumentList "/c $cmd > `"$log`" 2>&1" `
            -WorkingDirectory $dir -WindowStyle Hidden -PassThru
        Set-Content -Path (Join-Path $Run "$s.pid") -Value $p.Id
    }
    Wait-Ready "api" { Test-Url "http://localhost:8000/health" }
    Wait-Ready "web" { Test-Url "http://localhost:5173" }
    Wait-Ready "worker" { Select-String -Path (Join-Path $Run "worker.log") -Pattern "ready" -Quiet -ErrorAction SilentlyContinue }
    Write-Host ""
    Write-Host "TonicBridge is up" -ForegroundColor Green
    Write-Host "  App:      http://localhost:5173"
    Write-Host "  API docs: http://localhost:8000/docs"
    Write-Host "  Logs:     .\dev logs   (or .\dev logs worker)"
    Write-Host "  Stop:     .\dev down"
}

function Down {
    foreach ($s in $Services) {
        $id = Get-ServicePid $s
        if ($id) {
            Write-Host "> stopping $s"
            # /T stops the whole process tree (uv, python, reload watcher, node).
            & taskkill.exe /PID $id /T /F 2>&1 | Out-Null
        }
        Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Run "$s.pid")
    }
    Write-Host "stopped" -ForegroundColor Green
}

function Status {
    foreach ($s in $Services) {
        $id = Get-ServicePid $s
        if ($id) { Write-Host "${s}: running (pid $id)" } else { Write-Host "${s}: stopped" }
    }
}

function Logs($name) {
    if ($name) {
        Get-Content (Join-Path $Run "$name.log") -Tail 50 -Wait
    } else {
        foreach ($s in $Services) {
            Write-Host "==> $s" -ForegroundColor Cyan
            Get-Content (Join-Path $Run "$s.log") -Tail 20 -ErrorAction SilentlyContinue
        }
        Write-Host "(follow one service with: .\dev logs api | worker | web)"
    }
}

switch ($Command) {
    "setup"       { Setup }
    "models"      { Models }
    "up"          { Up }
    "down"        { Down }
    "status"      { Status }
    "logs"        { Logs $Arg }
    "test"        { Invoke-In $Api { uv run pytest -q } }
    "test-models" { $env:TB_RUN_MODEL_TESTS = "1"; Invoke-In $Api { uv run pytest -q -m real_models -s } }
    "check"       { Invoke-In $Api { uv run pytest -q }; Invoke-In $Web { npm run build } }
    "gen-api"     { Invoke-In $Web { npm run gen:api } }
    default {
        Write-Host "usage: .\dev <command>"
        Write-Host "  setup        once: install Python and web packages, create .env"
        Write-Host "  models       once: download and verify the separation models (~1.8 GB)"
        Write-Host "  up           start the API, worker and web app in the background"
        Write-Host "  status       what is running"
        Write-Host "  logs [name]  show logs (name = api, worker or web to follow one)"
        Write-Host "  down         stop everything"
        Write-Host "  test         backend tests (models faked, fast)"
        Write-Host "  test-models  real models on a test signal (set TB_TEST_SONG=C:\path\song.mp3 for a song)"
        Write-Host "  check        tests + web typecheck and build"
        Write-Host "  gen-api      regenerate the web app's API types after changing the API"
    }
}
