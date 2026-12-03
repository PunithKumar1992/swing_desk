@echo off
REM Start the SwingDesk terminal at http://localhost:8501
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  python -m venv .venv || goto :err
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || goto :err
)
.venv\Scripts\python -m streamlit run app.py --server.port 8501
goto :eof
:err
echo Setup failed. Check that Python 3.11+ is installed and on PATH.
pause
