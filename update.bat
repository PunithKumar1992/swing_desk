@echo off
REM Evening update. Schedule in Windows Task Scheduler at 7:30 PM, Monday-Friday.
cd /d "%~dp0"
.venv\Scripts\python update.py --wait >> data\exports\update_log.txt 2>&1
