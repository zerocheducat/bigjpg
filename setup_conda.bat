@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "ENV_NAME=bigjpg"
set "CONDA_BASE="

echo [bigjpg] Detecting Conda...
for /f "delims=" %%I in ('conda info --base 2^>nul') do if not defined CONDA_BASE set "CONDA_BASE=%%I"
if not defined CONDA_BASE if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set "CONDA_BASE=%USERPROFILE%\miniconda3"
if not defined CONDA_BASE if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" set "CONDA_BASE=%USERPROFILE%\anaconda3"
if not defined CONDA_BASE if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" set "CONDA_BASE=%LOCALAPPDATA%\miniconda3"
if not defined CONDA_BASE if exist "%LOCALAPPDATA%\anaconda3\Scripts\activate.bat" set "CONDA_BASE=%LOCALAPPDATA%\anaconda3"
if not defined CONDA_BASE if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" set "CONDA_BASE=C:\ProgramData\miniconda3"
if not defined CONDA_BASE if exist "C:\ProgramData\anaconda3\Scripts\activate.bat" set "CONDA_BASE=C:\ProgramData\anaconda3"
if not defined CONDA_BASE goto :no_conda

echo [bigjpg] Conda base: %CONDA_BASE%
call "%CONDA_BASE%\Scripts\activate.bat"
if errorlevel 1 goto :failed

conda run -n "%ENV_NAME%" python --version >nul 2>&1
if errorlevel 1 (
    echo [bigjpg] Creating environment "%ENV_NAME%" with Python 3.11...
    call conda create -n "%ENV_NAME%" python=3.11 pip -y
    if errorlevel 1 goto :failed
) else (
    echo [bigjpg] Environment "%ENV_NAME%" already exists; it will be repaired in place.
)

call conda activate "%ENV_NAME%"
if errorlevel 1 goto :failed

echo [bigjpg] Python executable:
where python
python --version

echo.
echo [bigjpg] Installing pinned PyTorch 2.4.0 + CUDA 12.4...
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed
python -m pip install --upgrade --force-reinstall torch==2.4.0+cu124 torchvision==0.19.0+cu124 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto :failed

echo.
echo [bigjpg] Installing application dependencies without allowing Spandrel to replace PyTorch...
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed
python -m pip install --no-deps spandrel==0.4.2
if errorlevel 1 goto :failed

echo.
echo [bigjpg] Verifying imports and CUDA...
python -c "import torch, torchvision, customtkinter, tkinterdnd2, cv2, spandrel, PIL, numpy; print('Environment: %ENV_NAME%'); print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('customtkinter:', customtkinter.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
if errorlevel 1 goto :failed

echo.
echo [bigjpg] Environment setup completed successfully.
echo Start the app with run.bat or run_conda.bat.
pause
exit /b 0

:no_conda
echo.
echo [ERROR] Conda could not be located.
echo Open Anaconda Prompt and run this file once, or install Miniconda/Anaconda.
echo The script checked PATH and the standard per-user/System-wide install folders.
pause
exit /b 1

:failed
echo.
echo [ERROR] Environment setup/repair failed. Read the error above; this window will remain open.
pause
exit /b 1
