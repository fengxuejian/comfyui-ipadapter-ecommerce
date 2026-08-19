# =============================================================
#  ComfyUI + IP-Adapter 一键安装脚本 (Windows)
#  用法: 在 PowerShell 中执行
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # 首次需允许脚本
#    .\setup_windows.ps1
# =============================================================

$ErrorActionPreference = "Stop"

# 项目根目录 = 本脚本的上一级
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
Write-Host "==> 项目目录: $ProjectRoot" -ForegroundColor Cyan

# ---------- 1. 检查依赖 ----------
Write-Host "`n[1/5] 检查依赖..." -ForegroundColor Cyan

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "[错误] 未检测到 Git，请先安装: https://git-scm.com/downloads" -ForegroundColor Red
    exit 1
}
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "[错误] 未检测到 Python，请先安装 Python 3.10+ 并勾选 'Add to PATH'" -ForegroundColor Red
    exit 1
}
Write-Host "[OK] Git / Python 已就绪" -ForegroundColor Green

# ---------- 2. 克隆 ComfyUI ----------
Write-Host "`n[2/5] 克隆 ComfyUI..." -ForegroundColor Cyan

if (Test-Path "$ProjectRoot\ComfyUI") {
    Write-Host "[跳过] ComfyUI 目录已存在"
} else {
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$ProjectRoot\ComfyUI"
    if ($LASTEXITCODE -ne 0) { Write-Host "[错误] ComfyUI 克隆失败" -ForegroundColor Red; exit 1 }
    Write-Host "[OK] ComfyUI 克隆完成" -ForegroundColor Green
}

# ---------- 3. 安装 Python 依赖 ----------
Write-Host "`n[3/5] 安装 ComfyUI Python 依赖（首次较慢）..." -ForegroundColor Cyan

python -m pip install --upgrade pip
python -m pip install -r "$ProjectRoot\ComfyUI\requirements.txt"
if ($LASTEXITCODE -ne 0) { Write-Host "[错误] 依赖安装失败" -ForegroundColor Red; exit 1 }
Write-Host "[OK] 依赖安装完成" -ForegroundColor Green

# ---------- 4. 安装 IP-Adapter 自定义节点 ----------
Write-Host "`n[4/5] 安装 IP-Adapter 自定义节点..." -ForegroundColor Cyan

$NodesDir = "$ProjectRoot\ComfyUI\custom_nodes"
New-Item -ItemType Directory -Force -Path $NodesDir | Out-Null

if (Test-Path "$NodesDir\ComfyUI_IPAdapter_plus") {
    Write-Host "[跳过] ComfyUI_IPAdapter_plus 已存在"
} else {
    git clone --depth 1 https://github.com/cubiq/ComfyUI_IPAdapter_plus.git "$NodesDir\ComfyUI_IPAdapter_plus"
    if ($LASTEXITCODE -ne 0) { Write-Host "[错误] IP-Adapter 节点克隆失败" -ForegroundColor Red; exit 1 }
    Write-Host "[OK] IP-Adapter 节点安装完成" -ForegroundColor Green
}

# ---------- 5. 下载模型 ----------
Write-Host "`n[5/5] 下载模型（SD1.5 + IP-Adapter Plus，约 7GB）..." -ForegroundColor Cyan

python "$ProjectRoot\scripts\download_models.py" --comfyui-dir "$ProjectRoot\ComfyUI" --type sd15

# ---------- 完成 ----------
Write-Host "`n==============================================" -ForegroundColor Green
Write-Host "  安装完成！" -ForegroundColor Green
Write-Host "  启动方式: 运行 scripts\start_windows.bat" -ForegroundColor Green
Write-Host "  或: python ComfyUI\main.py" -ForegroundColor Green
Write-Host "  浏览器访问: http://127.0.0.1:8188" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green
