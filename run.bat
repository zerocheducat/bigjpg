@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "ENV_NAME=bigjpg"
set "CONDA_BASE="

for /f "delims=" %%I in ('conda info --base 2^>nul') do if not defined CONDA_BASE set "CONDA_BASE=%%I"
if not defined CONDA_BASE if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set "CONDA_BASE=%USERPROFILE%\miniconda3"
if not defined CONDA_BASE if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" set "CONDA_BASE=%USERPROFILE%\anaconda3"
if not defined CONDA_BASE if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" set "CONDA_BASE=%LOCALAPPDATA%\miniconda3"
if not defined CONDA_BASE if exist "%LOCALAPPDATA%\anaconda3\Scripts\activate.bat" set "CONDA_BASE=%LOCALAPPDATA%\anaconda3"
if not defined CONDA_BASE if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" set "CONDA_BASE=C:\ProgramData\miniconda3"
if not defined CONDA_BASE if exist "C:\ProgramData\anaconda3\Scripts\activate.bat" set "CONDA_BASE=C:\ProgramData\anaconda3"
if not defined CONDA_BASE goto :no_conda

call "%CONDA_BASE%\Scripts\activate.bat" "%ENV_NAME%"
if errorlevel 1 goto :no_env

echo [bigjpg 2.0] Environment: %CONDA_DEFAULT_ENV%
echo [bigjpg 2.0] Python: %CONDA_PREFIX%\python.exe

python -c "import customtkinter, tkinterdnd2, torch, torchvision, cv2, spandrel" >nul 2>&1
if errorlevel 1 goto :missing_deps

echo.
python -c "import torch; print('[bigjpg 2.0] torch:', torch.__version__); print('[bigjpg 2.0] PyTorch CUDA runtime:', torch.version.cuda); print('[bigjpg 2.0] CUDA available:', torch.cuda.is_available()); print('[bigjpg 2.0] GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 2)"
if errorlevel 2 goto :cuda_missing

python main.py
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" goto :app_failed
exit /b 0

:no_conda
echo.
echo [ERROR] Conda could not be located.
echo Run setup_conda.bat once from Anaconda Prompt.
pause
exit /b 1

:no_env
echo.
echo [ERROR] Conda environment "%ENV_NAME%" could not be activated.
echo Run setup_conda.bat first.
pause
exit /b 1

:missing_deps
echo.
echo [ERROR] Environment "%ENV_NAME%" exists, but one or more dependencies are missing.
echo Run setup_conda.bat to install/repair them.
echo.
echo Diagnostic import follows:
python -c "import customtkinter, tkinterdnd2, torch, torchvision, cv2, spandrel"
pause
exit /b 1

:cuda_missing
echo.
echo [ERROR] CUDA is unavailable in the "%ENV_NAME%" environment.
echo bigjpg will not silently fall back to CPU inference.
echo.
echo Check the output above. If PyTorch CUDA runtime is None, a CPU-only torch build is installed.
echo Repair the environment with setup_conda.bat or reinstall the CUDA PyTorch build manually.
pause
exit /b 2

:app_failed
echo.
echo [ERROR] bigjpg exited with code %APP_EXIT%.
echo The traceback above is preserved for diagnosis.
pause
exit /b %APP_EXIT%
