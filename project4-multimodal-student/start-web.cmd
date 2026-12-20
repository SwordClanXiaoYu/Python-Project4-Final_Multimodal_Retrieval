@echo off
cd /d "%~dp0"
if exist "..\.web-env\Scripts\python.exe" (
 "..\.web-env\Scripts\python.exe" web.py
) else (
 python web.py
)
pause
