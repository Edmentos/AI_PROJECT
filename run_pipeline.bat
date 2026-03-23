@echo off
<<<<<<< HEAD
setlocal

REM =============================================================================
REM LIGHTGBM INTRADAY TRADING SYSTEM - FULL PIPELINE
REM Runs:
REM   1) data prep
REM   2) labeling
REM   3) dataset build
REM   4) LightGBM training
REM   5) evaluation + backtest
REM
REM Current setup:
REM   - random 5 tickers only
REM   - GPU training enabled
REM =============================================================================
=======
REM ============================================================================
REM LIGHTGBM INTRADAY TRADING SYSTEM - SINGLE RUN PIPELINE
REM Runs end-to-end: data prep -> labeling -> dataset build -> train -> evaluate
REM ============================================================================
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015

echo.
echo ================================================================================
echo LIGHTGBM TRADING SYSTEM - FULL PIPELINE
echo ================================================================================
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM CONFIG
REM -----------------------------------------------------------------------------
set RANDOM_TICKERS=5
set RANDOM_SEED=42

set TRAIN_YEARS=3
set VAL_YEARS=1
set TEST_YEARS=1

set VOL_WINDOW=60
set HORIZON=30
set TP_MULT=1.8
set SL_MULT=1.2
set MIN_VOL_FLOOR=1e-5

set SEQUENCE_LENGTH=60

set EPOCHS=500
set LEARNING_RATE=0.03
set PATIENCE=40
set NUM_LEAVES=127
set MAX_DEPTH=-1
set MIN_DATA_IN_LEAF=100
set FEATURE_FRACTION=0.85
set BAGGING_FRACTION=0.85
set BAGGING_FREQ=1
set LAMBDA_L1=0.0
set LAMBDA_L2=2.0
set MAX_BIN=63
set MAX_CLASS_WEIGHT=6.0
set DEVICE_TYPE=gpu
set GPU_PLATFORM_ID=0
set GPU_DEVICE_ID=0
set TRADING_COST=0.0005
set MAX_HOLDING_BARS=30
set NUM_SAMPLE_TICKERS=5

REM -----------------------------------------------------------------------------
REM OPTIONAL CLEANUP
REM -----------------------------------------------------------------------------
=======
REM Optional cleanup of prior generated folders
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
if exist data rmdir /s /q data
if exist labeled rmdir /s /q labeled
if exist datasets rmdir /s /q datasets
if exist output rmdir /s /q output

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 1: DATA PREPARATION
REM -----------------------------------------------------------------------------
echo [STEP 1/5] Data Preparation...
python script1_data_preparation.py ^
    --data_dir rawSP500data ^
    --output_dir data ^
    --random_tickers %RANDOM_TICKERS% ^
    --random_seed %RANDOM_SEED% ^
    --train_years %TRAIN_YEARS% ^
    --val_years %VAL_YEARS% ^
    --test_years %TEST_YEARS% ^
    --scaler_type standard ^
    --clip_train_std 8.0
=======
REM STEP 1: Data Preparation
echo [STEP 1/5] Data Preparation...
python script1_data_preparation.py ^
    --data_dir rawSP500data ^
    --output_dir data
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
if errorlevel 1 exit /b 1
echo Complete
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 2: LABEL GENERATION
REM -----------------------------------------------------------------------------
echo [STEP 2/5] Label Generation...
python script2_labeling.py ^
    --input_dir data ^
    --output_dir labeled ^
    --window %VOL_WINDOW% ^
    --horizon %HORIZON% ^
    --tp_multiplier %TP_MULT% ^
    --sl_multiplier %SL_MULT% ^
    --min_vol_floor %MIN_VOL_FLOOR%
=======
REM STEP 2: Label Generation
echo [STEP 2/5] Label Generation (TP=1.2x, SL=1.2x, horizon=45min)...
python script2_labeling.py ^
    --input_dir data ^
    --output_dir labeled ^
    --window 60 ^
    --horizon 45 ^
    --tp_multiplier 1.2 ^
    --sl_multiplier 1.2
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
if errorlevel 1 exit /b 1
echo Complete
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 3: DATASET BUILDING
REM -----------------------------------------------------------------------------
echo [STEP 3/5] Dataset Building...
python script3_dataset_builder.py ^
    --input_dir labeled ^
    --output_dir datasets ^
    --sequence_length %SEQUENCE_LENGTH%
=======
REM STEP 3: Dataset Building
echo [STEP 3/5] Dataset Building (90-min sequences)...
python script3_dataset_builder.py ^
    --input_dir labeled ^
    --output_dir datasets ^
    --sequence_length 90
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
if errorlevel 1 exit /b 1
echo Complete
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 4: LIGHTGBM TRAINING
REM -----------------------------------------------------------------------------
echo [STEP 4/5] Training (LightGBM GPU)...
python script4_train_lstm.py ^
    --data_dir datasets ^
    --labeled_dir labeled ^
    --output_dir output ^
    --epochs %EPOCHS% ^
    --learning_rate %LEARNING_RATE% ^
    --num_leaves %NUM_LEAVES% ^
    --max_depth %MAX_DEPTH% ^
    --min_data_in_leaf %MIN_DATA_IN_LEAF% ^
    --feature_fraction %FEATURE_FRACTION% ^
    --bagging_fraction %BAGGING_FRACTION% ^
    --bagging_freq %BAGGING_FREQ% ^
    --lambda_l1 %LAMBDA_L1% ^
    --lambda_l2 %LAMBDA_L2% ^
    --max_bin %MAX_BIN% ^
    --patience %PATIENCE% ^
    --max_class_weight %MAX_CLASS_WEIGHT% ^
    --device_type %DEVICE_TYPE% ^
    --gpu_platform_id %GPU_PLATFORM_ID% ^
    --gpu_device_id %GPU_DEVICE_ID% ^
    --trading_cost %TRADING_COST% ^
    --max_holding_bars %MAX_HOLDING_BARS% ^
    --seed %RANDOM_SEED% ^
    --allow_cpu_fallback
=======
REM STEP 4: LightGBM GPU Training
echo [STEP 4/5] Training (LightGBM GPU)...
python script4_train_lstm.py ^
    --data_dir datasets ^
    --output_dir output ^
    --epochs 500 ^
    --learning_rate 0.05 ^
    --patience 50 ^
    --num_leaves 127 ^
    --feature_fraction 0.9 ^
    --bagging_fraction 0.9 ^
    --seed 42
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
if errorlevel 1 exit /b 1
echo Complete
echo.

<<<<<<< HEAD
REM -----------------------------------------------------------------------------
REM STEP 5: EVALUATION + BACKTEST
REM -----------------------------------------------------------------------------
=======
REM STEP 5: Evaluation + Backtesting
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
echo [STEP 5/5] Evaluation...
python script5_evaluation.py ^
    --data_dir datasets ^
    --labeled_dir labeled ^
    --model_dir output ^
    --output_dir output ^
<<<<<<< HEAD
    --trading_cost %TRADING_COST% ^
    --max_holding_bars %MAX_HOLDING_BARS% ^
    --num_sample_tickers %NUM_SAMPLE_TICKERS%
=======
    --trading_cost 0.0005 ^
    --num_samples 5
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
if errorlevel 1 exit /b 1
echo Complete
echo.

echo ================================================================================
echo PIPELINE COMPLETE
<<<<<<< HEAD
echo Results are in:
echo   output\reports
echo   output\models
echo ================================================================================
pause
endlocal
=======
echo Results are in output/reports and output/models
echo ================================================================================
pause
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
