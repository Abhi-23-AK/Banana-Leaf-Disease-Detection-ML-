@echo off
REM =========================================
REM BANANA LEAF - MODEL RETRAINING SCRIPT
REM =========================================

echo.
echo ============================================
echo  🍃 BANANA LEAF MODEL RETRAINING
echo ============================================
echo.

REM Navigate to the correct directory
cd /d "GUI\app\ml_models"

if not exist "train_model.py" (
    echo ❌ ERROR: train_model.py not found!
    echo Please run this script from the project root directory
    pause
    exit /b 1
)

echo 📍 Current directory: %cd%
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)

echo ✅ Python is available
echo.

REM Check if required libraries are installed
echo 📦 Checking required packages...
python -c "import sklearn; import pandas; print('✅ All packages installed')" >nul 2>&1
if errorlevel 1 (
    echo ❌ ERROR: Required packages not installed
    echo Installing required packages...
    pip install scikit-learn pandas numpy
)

echo.
echo ============================================
echo  🚀 STARTING TRAINING...
echo ============================================
echo.

REM Run the training script
python train_model.py

echo.
echo ============================================
echo  ✅ TRAINING COMPLETE!
echo ============================================
echo.
echo Generated files:
echo ✅ LogisticRegression.pkl
echo ✅ DecisionTree.pkl
echo ✅ RandomForest.pkl
echo ✅ SVM.pkl
echo ✅ label_encoders.pkl (NEW)
echo ✅ scaler.pkl (NEW)
echo ✅ accuracies.json
echo.
echo You can now restart Django and test the predictions!
echo.
pause
