@echo off
rem Creates .venv in this repository with Python 3.13, AequilibraE 2.0 and the build tools, and installs simpletour
rem in editable mode (it rebuilds on import, so run Python through scripts\dev.bat afterwards).
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d %~dp0..
uv venv .venv --python 3.13 --allow-existing || exit /b 1
uv pip install --python .venv\Scripts\python.exe "aequilibrae==2.0.0" meson-python ninja "cython>=3.1" "numpy>=2.4.6" pyyaml pyarrow pytest --group lint || exit /b 1
uv pip install --python .venv\Scripts\python.exe --no-build-isolation -e . || exit /b 1
