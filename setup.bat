@echo off
REM Windows installer for AI-Multifunctional-RIS.
REM Creates .venv (inheriting system packages so an existing torch/openEMS install is reused),
REM installs requirements, installs the package in editable mode and runs the test suite.
setlocal
cd /d "%~dp0"
set PY=python
if not "%RIS_PYTHON%"=="" set PY=%RIS_PYTHON%
%PY% --version || (echo Python not found. Set RIS_PYTHON to your python.exe & exit /b 1)
if not exist .venv (
  %PY% -m venv --system-site-packages .venv || exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || exit /b 1
python -m pip install -e . || exit /b 1
echo.
echo Checking openEMS bindings (configs\solvers.yaml: openems.install_path)...
python -c "import sys; sys.path.insert(0,'src'); from ris.simulation.openems_unitcell import openems_available as a; print(a())"
echo.
echo Running tests...
python -m pytest -q tests -p no:cacheprovider
echo.
echo Setup finished. Start the application with start.bat
endlocal
