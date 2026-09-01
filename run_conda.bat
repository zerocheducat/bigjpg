@echo off
cd /d "%~dp0"
call "%~dp0run.bat"
if errorlevel 1 pause
