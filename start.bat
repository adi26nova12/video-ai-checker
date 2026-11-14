@echo off
cd /d "%~dp0"
set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if exist "%PY_EXE%" (
    "%PY_EXE%" server.py
) else (
    python server.py
)
