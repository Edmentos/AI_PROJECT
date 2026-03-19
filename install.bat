@echo off
REM ============================================================================
REM INSTALLATION SCRIPT FOR LIGHTGBM INTRADAY TRADING SYSTEM
REM ============================================================================

echo.
echo ================================================================================
echo LightGBM Intraday Trading System - Installation
echo ================================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH!
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo Python detected:
python --version
echo.

REM Check if pip is installed
pip --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: pip is not installed!
    echo Please reinstall Python with pip included.
    pause
    exit /b 1
)

echo pip detected:
pip --version
echo.

REM Upgrade pip
echo [Step 1/3] Upgrading pip...
echo ----------------------------------------
python -m pip install --upgrade pip
echo.

REM Install dependencies
echo [Step 2/3] Installing Python dependencies...
echo ----------------------------------------
echo Installing: numpy, pandas, lightgbm, scikit-learn, matplotlib, seaborn
echo.
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies!
    pause
    exit /b 1
)
echo.

REM Check if NVIDIA GPU is available
echo [Step 3/3] Checking for LightGBM GPU support...
echo ----------------------------------------
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU detected or drivers not installed.
    echo Training will fail unless you run with --allow_cpu_fallback.
    echo.
    echo To enable LightGBM GPU acceleration:
    echo   1. Install NVIDIA GPU drivers
    echo   2. Install OpenCL runtime supported by your GPU driver
    echo   3. Install LightGBM with GPU support
    echo.
) else (
    echo NVIDIA GPU detected!
    nvidia-smi
    echo.
    echo Verifying LightGBM import...
    python -c "import lightgbm as lgb; print('LightGBM version:', lgb.__version__)"
)

echo.
echo ================================================================================
echo Installation Complete!
echo ================================================================================
echo.
echo Verifying installation...
python -c "import numpy, pandas, lightgbm, sklearn, matplotlib, seaborn; print('✓ All packages imported successfully')"
python -c "import lightgbm as lgb; print(f'✓ LightGBM version: {lgb.__version__}')"
echo.
echo You can now run the trading system using:
echo   run_pipeline.bat
echo.
echo ================================================================================
echo.

pause
