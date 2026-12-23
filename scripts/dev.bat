@echo off
rem Runs a command with the MSVC environment and this repository's .venv first on PATH,
rem for example: scripts\dev.bat python -m pytest -q
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d %~dp0..
set PATH=%~dp0..\.venv\Scripts;%PATH%
%*
