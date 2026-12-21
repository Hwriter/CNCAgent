@echo off
cd /d "%~dp0"
python.exe web.py
if errorlevel 1 pause
