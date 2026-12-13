@echo off
setlocal
cd /d "%~dp0"
if not defined OPENBLAS_NUM_THREADS set "OPENBLAS_NUM_THREADS=1"
if not exist ".venv\Scripts\pythonw.exe" goto setup
if not exist "models\yolo11n_person_face_320_openvino_model\det.xml" goto setup
if not exist "models\yolo11n_person_face_320_openvino_model\det.bin" goto setup
start "" ".venv\Scripts\pythonw.exe" "%~dp0app.py"
exit /b 0

:setup
echo Run prepare.cmd first. See README.md.
pause
exit /b 1
