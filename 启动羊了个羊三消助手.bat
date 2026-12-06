@echo off
chcp 65001 >nul
set PYTHONUTF8=1
pushd "%~dp0"

set "PYEXE="
if exist "%USERPROFILE%\miniconda3\python.exe" (
    "%USERPROFILE%\miniconda3\python.exe" -c "import PyQt6, cv2, numpy" >nul 2>&1 && set "PYEXE=%USERPROFILE%\miniconda3\python.exe"
)
if not defined PYEXE (
    if exist "C:\Users\longlong\miniconda3\python.exe" (
        "C:\Users\longlong\miniconda3\python.exe" -c "import PyQt6, cv2, numpy" >nul 2>&1 && set "PYEXE=C:\Users\longlong\miniconda3\python.exe"
    )
)
if not defined PYEXE (
    for %%P in (python.exe py.exe) do (
        where %%P >nul 2>&1 && (
            %%P -c "import PyQt6, cv2, numpy" >nul 2>&1 && set "PYEXE=%%P"
        )
    )
)

if not defined PYEXE (
    echo [错误] 未找到已安装 PyQt6、opencv-python、numpy 的 Python 环境。
    echo 请先执行: pip install PyQt6 opencv-python numpy
    popd
    pause
    exit /b 1
)

echo 正在启动【羊了个羊 · 三消全自动通关助手】...
echo 使用 Python: %PYEXE%
"%PYEXE%" -m ylgy_match3.app.main %*
if errorlevel 1 (
    echo.
    echo [程序异常退出，错误码 %errorlevel%]
    pause
)
popd
