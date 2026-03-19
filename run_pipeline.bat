@echo off
REM ============================================================================
REM LIGHTGBM INTRADAY TRADING SYSTEM - SINGLE RUN PIPELINE
REM Runs end-to-end: data prep -> labeling -> dataset build -> train -> evaluate
REM ============================================================================

echo.
echo ================================================================================
echo LIGHTGBM TRADING SYSTEM - FULL PIPELINE
echo ================================================================================
echo.

REM Optional cleanup of prior generated folders
if exist data rmdir /s /q data
if exist labeled rmdir /s /q labeled
if exist datasets rmdir /s /q datasets
if exist output rmdir /s /q output

REM STEP 1: Data Preparation
echo [STEP 1/5] Data Preparation...
python script1_data_preparation.py ^
    --data_dir rawSP500data ^
    --output_dir data
if errorlevel 1 exit /b 1
echo Complete
echo.

REM STEP 2: Label Generation
echo [STEP 2/5] Label Generation (TP=1.2x, SL=1.2x, horizon=45min)...
python script2_labeling.py ^
    --input_dir data ^
    --output_dir labeled ^
    --window 60 ^
    --horizon 45 ^
    --tp_multiplier 1.2 ^
    --sl_multiplier 1.2
if errorlevel 1 exit /b 1
echo Complete
echo.

REM STEP 3: Dataset Building
echo [STEP 3/5] Dataset Building (90-min sequences)...
python script3_dataset_builder.py ^
    --input_dir labeled ^
    --output_dir datasets ^
    --sequence_length 90
if errorlevel 1 exit /b 1
echo Complete
echo.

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
if errorlevel 1 exit /b 1
echo Complete
echo.

REM STEP 5: Evaluation + Backtesting
echo [STEP 5/5] Evaluation...
python script5_evaluation.py ^
    --data_dir datasets ^
    --labeled_dir labeled ^
    --model_dir output ^
    --output_dir output ^
    --trading_cost 0.0005 ^
    --num_samples 5
if errorlevel 1 exit /b 1
echo Complete
echo.

echo ================================================================================
echo PIPELINE COMPLETE
echo Results are in output/reports and output/models
echo ================================================================================
pause
