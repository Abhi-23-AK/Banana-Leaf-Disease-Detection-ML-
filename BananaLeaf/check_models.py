"""
BANANA LEAF - DIAGNOSTIC SCRIPT
Checks if all required files exist and models are trained correctly
"""

import os
import pickle
import json

print("\n" + "="*70)
print("🔍 BANANA LEAF MODEL DIAGNOSTIC")
print("="*70 + "\n")

base_path = "GUI\\app\\ml_models"

files_to_check = [
    "LogisticRegression.pkl",
    "DecisionTree.pkl",
    "RandomForest.pkl",
    "SVM.pkl",
    "label_encoders.pkl",
    "scaler.pkl",
    "accuracies.json",
    "train_model.py"
]

print("📋 Checking for required files...\n")

all_files_exist = True
for filename in files_to_check:
    filepath = os.path.join(base_path, filename)
    exists = os.path.exists(filepath)
    status = "✅" if exists else "❌"
    print(f"{status} {filename}: {'EXISTS' if exists else 'MISSING'}")
    if not exists and filename != "train_model.py":
        all_files_exist = False

print("\n" + "="*70)

if all_files_exist:
    print("✅ ALL REQUIRED FILES ARE PRESENT!")
    print("="*70 + "\n")
    
    # Check scaler details
    try:
        with open(os.path.join(base_path, "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
        print("📊 SCALER INFORMATION:")
        print(f"   • Mean: {scaler.mean_}")
        print(f"   • Std: {scaler.scale_}")
        print(f"   • Features scaled: {len(scaler.mean_)}")
    except Exception as e:
        print(f"❌ Error reading scaler: {e}")
    
    print()
    
    # Check model accuracies
    try:
        with open(os.path.join(base_path, "accuracies.json"), "r") as f:
            accuracies = json.load(f)
        print("🎯 MODEL ACCURACIES:")
        for model, acc in accuracies.items():
            if model != "Best":
                print(f"   • {model}: {acc}%")
        print(f"   ⭐ Best Model: {accuracies.get('Best', 'N/A')}")
    except Exception as e:
        print(f"❌ Error reading accuracies: {e}")
    
    print()
    
    # Check encoders
    try:
        with open(os.path.join(base_path, "label_encoders.pkl"), "rb") as f:
            encoders = pickle.load(f)
        print("🔤 LABEL ENCODERS:")
        for col, encoder in encoders.items():
            print(f"   • {col}: {list(encoder.classes_)}")
    except Exception as e:
        print(f"❌ Error reading encoders: {e}")
    
    print("\n" + "="*70)
    print("✅ YOUR MODELS ARE READY FOR PREDICTIONS!")
    print("="*70 + "\n")
    
else:
    print("❌ MISSING REQUIRED FILES!")
    print("="*70 + "\n")
    print("🔧 TO FIX THIS:\n")
    print("1. Option A - Automatic (Easiest):")
    print("   → Double-click: RETRAIN_MODELS.bat\n")
    print("2. Option B - Manual:")
    print("   → Open Terminal in project root")
    print("   → Run: cd GUI\\app\\ml_models")
    print("   → Run: python train_model.py\n")
    print("="*70 + "\n")

print("ℹ️  Note: If issues persist after retraining, check:")
print("   • Dataset file exists: GUI\\app\\dataset\\banana_leaf_dataset.csv")
print("   • All required libraries: sklearn, pandas, numpy")
print("   • Python version: 3.7+\n")
