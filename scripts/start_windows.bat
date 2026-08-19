@echo off
REM =============================================================
REM  启动 ComfyUI (Windows)
REM  用法: 双击运行或命令行执行 start_windows.bat
REM =============================================================
chcp 65001 >nul
cd /d "%~dp0..\ComfyUI"

echo [启动] ComfyUI 服务，请稍候...
echo [访问] 浏览器打开 http://127.0.0.1:8188
echo [提示] 若显存不足，可加上 --lowvram 参数
echo.

python main.py
pause
