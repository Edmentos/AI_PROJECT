@echo off
<<<<<<< HEAD
setlocal

REM =============================================================================
REM INSTALLATION SCRIPT FOR LIGHTGBM INTRADAY TRADING SYSTEM
REM Installs Python dependencies and attempts GPU-enabled LightGBM setup
REM =============================================================================
=======
REM ============================================================================
REM INSTALLATION SCRIPT FOR LIGHTGBM INTRADAY TRADING SYSTEM
REM ============================================================================
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015

echo.
echo ================================================================================
echo LightGBM Intraday Trading System - Installation
echo ================================================================================
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 0: CHECK PYTHON
REM -----------------------------------------------------------------------------
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH.
    echo Please install Python 3.10+ and make sure python works in terminal.
=======
REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH!
    echo Please install Python 3.8+ from https://www.python.org/
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
    pause
    exit /b 1
)

echo Python detected:
python --version
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 1: CHECK PIP
REM -----------------------------------------------------------------------------
python -m pip --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: pip is not installed.
=======
REM Check if pip is installed
pip --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: pip is not installed!
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
    echo Please reinstall Python with pip included.
    pause
    exit /b 1
)

echo pip detected:
<<<<<<< HEAD
python -m pip --version
echo.

REM -----------------------------------------------------------------------------
REM STEP 2: UPGRADE PIP / BUILD TOOLS
REM -----------------------------------------------------------------------------
echo [Step 1/5] Upgrading pip, setuptools, wheel...
echo -------------------------------------------------------------------------------
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo ERROR: Failed to upgrade pip tooling.
=======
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
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
    pause
    exit /b 1
)
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 3: INSTALL BASE DEPENDENCIES
REM -----------------------------------------------------------------------------
echo [Step 2/5] Installing base Python dependencies...
echo -------------------------------------------------------------------------------
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies from requirements.txt
    pause
    exit /b 1
)
echo.

REM -----------------------------------------------------------------------------
REM STEP 4: CHECK NVIDIA GPU
REM -----------------------------------------------------------------------------
echo [Step 3/5] Checking NVIDIA GPU...
echo -------------------------------------------------------------------------------
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU detected or drivers are not installed correctly.
    echo.
    echo The pipeline can still run, but LightGBM GPU training will not work.
    echo You can still use:
    echo   --device_type cpu
    echo or
    echo   --allow_cpu_fallback
    echo.
    goto VERIFY_IMPORTS
)

echo NVIDIA GPU detected:
nvidia-smi
echo.

REM -----------------------------------------------------------------------------
REM STEP 5: TRY GPU-ENABLED LIGHTGBM INSTALL
REM -----------------------------------------------------------------------------
echo [Step 4/5] Installing / upgrading LightGBM with GPU support...
echo -------------------------------------------------------------------------------
echo Attempting GPU-capable LightGBM build...
python -m pip uninstall -y lightgbm >nul 2>&1
python -m pip install lightgbm --config-settings=cmake.define.USE_GPU=ON
if errorlevel 1 (
    echo.
    echo WARNING: GPU LightGBM installation failed.
    echo Falling back to standard LightGBM install.
    echo The training script may still run with --allow_cpu_fallback.
    echo.
    python -m pip install lightgbm
)

echo.

REM -----------------------------------------------------------------------------
REM STEP 6: VERIFY IMPORTS AND LIGHTGBM STATUS
REM -----------------------------------------------------------------------------
:VERIFY_IMPORTS
echo [Step 5/5] Verifying installation...
echo -------------------------------------------------------------------------------

python -c "import numpy, pandas, sklearn, matplotlib, seaborn, lightgbm; print('All core packages imported successfully')"
if errorlevel 1 (
    echo ERROR: One or more Python packages failed to import.
    pause
    exit /b 1
)

python -c "import lightgbm as lgb; print('LightGBM version:', lgb.__version__)"
if errorlevel 1 (
    echo ERROR: LightGBM failed to import.
    pause
    exit /b 1
)

echo.
echo Running a basic LightGBM GPU capability check...
python -c "import lightgbm as lgb; import numpy as np; X=np.random.rand(200,10); y=np.random.randint(0,3,200); d=lgb.Dataset(X,label=y); params={'objective':'multiclass','num_class':3,'device_type':'gpu','verbosity':-1}; print('Attempting GPU train...'); lgb.train(params,d,num_boost_round=2); print('GPU test succeeded')" 2>nul
if errorlevel 1 (
    echo WARNING: LightGBM imported, but GPU training test did not succeed.
    echo This usually means LightGBM was not built with working GPU support.
    echo Your pipeline can still run with CPU fallback.
) else (
    echo GPU training test succeeded.
=======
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
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
)

echo.
echo ================================================================================
<<<<<<< HEAD
echo Installation Complete
echo ================================================================================
echo.
echo Next step:
echo   run_pipeline.bat
echo.
echo If GPU training still fails inside the pipeline, use:
echo   --allow_cpu_fallback
echo.
pause
endlocal
=======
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
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
