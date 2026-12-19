@echo off
rem High-quality PREVIEW: one short clip rendered natively at the final resolution + settings, then opened.
rem   Preview-Video.bat sims            -> one 2D simulation, 1080p 60 fps   (about 2-5 minutes)
rem   Preview-Video.bat sims 4k         -> the same in 4K
rem   Preview-Video.bat marble          -> ~15 s marble race, 1080p 30 fps  (about 20-40 minutes on a laptop)
rem   Preview-Video.bat space 1440p     -> ~20 s space scene, 1440p
rem What you see is exactly what the full video looks like (same renderer, same resolution, same encoder).
rem Open site\player.html to watch it full screen, or double-click the video.
setlocal
cd /d "%~dp0.."
set CAT=%~1
if "%CAT%"=="" set CAT=sims
set RES=%~2
if "%RES%"=="" set RES=1080p
python -m pip install -q numpy scipy opencv-python-headless pillow
if /i "%CAT%"=="sims" (
  python runner\sims\make.py --minutes 0.2 --shorts 0 --res %RES% --out out\preview
  goto open
)
if not defined BLENDER (
  for /d %%D in ("%~dp0blender-*" "%~dp0..\..\..\tools\blender-*") do if exist "%%~D\blender.exe" set "BLENDER=%%~D\blender.exe"
)
if not defined BLENDER (
  echo Blender not found - run Make-3D-Video.bat once, it downloads it.
  pause
  exit /b 1
)
if /i "%CAT%"=="marble" (
  python runner\studio3d\make.py local --category marble --minutes 0.25 --shorts 0 --res %RES% --opts "{\"seconds\": 15}" --work out\preview
) else (
  python runner\studio3d\make.py local --category %CAT% --minutes 0.3 --shorts 0 --res %RES% --work out\preview
)
:open
for /f "delims=" %%F in ('powershell -NoProfile -Command "(Get-ChildItem out\preview -Recurse -Filter video.mp4 | Sort-Object LastWriteTime | Select-Object -Last 1).FullName"') do set VID=%%F
if defined VID (
  echo Preview: %VID%
  start "" "%VID%"
)
pause
