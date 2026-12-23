@echo off
rem Satisfy Motion: makes a new, different 9-minute simulation video in the approved neon style (4K, 60 fps).
rem   Make-Satisfy-Motion.bat          -> 9 minutes
rem   Make-Satisfy-Motion.bat 8        -> 8 minutes
rem   Make-Satisfy-Motion.bat 9 1080p  -> smaller and faster
rem Output: fleet_studio\out\satisfy_motion_<date-time>\  video.mp4, 2 Shorts, thumbnail.png, title.txt, report.json
cd /d "%~dp0.."
set MIN=%1
if "%MIN%"=="" set MIN=9
set RES=%2
if "%RES%"=="" set RES=4k
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmm"') do set STAMP=%%i
python runner\sims\pro_make.py --video --minutes %MIN% --res %RES% --out out\satisfy_motion_%STAMP%
pause
