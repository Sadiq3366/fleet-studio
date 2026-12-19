@echo off
rem Makes one new satisfying-simulations video on this PC (8-10 min + 2 Shorts + thumbnail + meta.json).
rem Output: fleet_studio\out\sims\<date-time>\   Every run is a new, different video.
rem Optional: Make-Sims-Video.bat 9 4k   (length in minutes, resolution 1080p / 1440p / 4k)
cd /d "%~dp0.."
python -m pip install -q numpy scipy opencv-python-headless pillow
set RES=%~2
if "%RES%"=="" set RES=1080p
if "%~1"=="" (
  python runner\sims\make.py --res %RES%
) else (
  python runner\sims\make.py --minutes %1 --res %RES%
)
pause
