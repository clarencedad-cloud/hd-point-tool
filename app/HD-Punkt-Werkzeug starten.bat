@echo off
rem Startet das HD-Punkt-Werkzeug lokal und oeffnet es im Browser.
cd /d "%~dp0"
start "" http://localhost:5191
python server.py
