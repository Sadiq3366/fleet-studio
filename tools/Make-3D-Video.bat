@echo off
rem Makes one new 3D video on this PC with Blender (EEVEE on the graphics card).
rem   Make-3D-Video.bat marble        -> Marble Run races, 8-10 min, 1080p 30 fps
rem   Make-3D-Video.bat space 3       -> Space & Universe, 3 minutes
rem   Make-3D-Video.bat marble 1 4k   -> 1 minute in 4K (slow)
rem Output: fleet_studio\out3d\<date-time>\  (video.mp4, short_1.mp4, thumbnail.jpg, meta.json)
rem A laptop needs several hours for 8 minutes of 3D - the website's cloud render is the fast way.
setlocal
cd /d "%~dp0.."
set CAT=%~1
if "%CAT%"=="" set CAT=marble
set MIN=%~2
set RES=%~3
if "%RES%"=="" set RES=1080p
python -m pip install -q numpy scipy opencv-python-headless pillow
rem Blender: BLENDER variable, or any tools\blender-* folder above this one; else download the portable version once
if not defined BLENDER (
  for /d %%D in ("%~dp0blender-*" "%~dp0..\..\..\tools\blender-*") do if exist "%%~D\blender.exe" set "BLENDER=%%~D\blender.exe"
)
if not defined BLENDER (
  echo Downloading Blender 5.3.1 portable (about 400 MB, only once^)...
  powershell -NoProfile -Command "Invoke-WebRequest https://download.blender.org/release/Blender5.3/blender-5.3.1-windows-x64.zip -OutFile '%~dp0blender.zip'; Expand-Archive '%~dp0blender.zip' '%~dp0' -Force; Remove-Item '%~dp0blender.zip'"
  set "BLENDER=%~dp0blender-5.3.1-windows-x64\blender.exe"
)
if "%MIN%"=="" (
  python runner\studio3d\make.py local --category %CAT% --res %RES% --work out3d
) else (
  python runner\studio3d\make.py local --category %CAT% --minutes %MIN% --res %RES% --work out3d
)
pause
