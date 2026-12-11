@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
pushd "%~dp0"
for %%P in (".venv\Scripts\python.exe" "%USERPROFILE%\miniconda3\python.exe" "python.exe" "py.exe") do (
    "%%~P" -c "import PyQt6.QtWidgets, cv2, numpy" >nul 2>&1 && (
        set "PYEXE=%%~P"
        goto :start
    )
)
echo 请先安装 Python 3.10 或更新版本，并执行 python -m pip install PyQt6 opencv-python numpy
popd
pause
exit /b 1

:start
"%PYEXE%" -m ylgy_brick.main %*
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
