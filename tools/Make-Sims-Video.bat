@echo off
rem Makes one new satisfying-simulations video on this PC (8-10 min + 2 Shorts + thumbnail + meta.json).
rem Output: fleet_studio\out\sims\<date-time>\   Every run is a new, different video.
rem Optional: Make-Sims-Video.bat 9      (length in minutes)
cd /d "%~dp0.."
python -m pip install -q numpy scipy opencv-python-headless pillow
if "%~1"=="" (
  python runner\sims\make.py
) else (
  python runner\sims\make.py --minutes %1
)
pause
