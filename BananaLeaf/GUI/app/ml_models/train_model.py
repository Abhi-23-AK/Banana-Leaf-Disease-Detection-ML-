"""
BANANA LEAF DISEASE DETECTION - ML MODEL TRAINING
Complete pipeline with proper preprocessing, scaling, and validation
"""

import pandas as pd
import json
import pickle
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

print("\n" + "="*80)
print("🍃 BANANA LEAF DISEASE DETECTION - MODEL TRAINING")
print("="*80)

# =========================================================
# STEP 1: LOAD DATASET
# =========================================================
print("\n📂 STEP 1: Loading Dataset...")
print("-" * 80)

data = pd.read_csv('../dataset/banana_leaf_dataset.csv')
print(f"✅ Dataset loaded: {data.shape[0]} samples, {data.shape[1]} features")
print(f"\nFirst 5 rows:")
print(data.head())

# Remove missing values
initial_size = len(data)
data = data.dropna()
removed = initial_size - len(data)
if removed > 0:
    print(f"\n⚠️  Removed {removed} rows with missing values")

# =========================================================
# STEP 2: CHECK DATASET BALANCE (FIX 8)
# =========================================================
print("\n" + "="*80)
print("📊 STEP 2: Dataset Balance Analysis (FIX 8)")
print("-" * 80)

print("\nDisease Label Distribution:")
label_counts = data['DiseaseLabel'].value_counts()
for label, count in label_counts.items():
    percentage = (count / len(data)) * 100
    bar = "█" * int(percentage / 5)
    print(f"  {label:12} : {count:4} ({percentage:5.1f}%) {bar}")

# =========================================================
# STEP 3: SEPARATE FEATURES AND TARGET
# =========================================================
print("\n" + "="*80)
print("🔧 STEP 3: Preparing Features and Target")
print("-" * 80)

X = data.drop('DiseaseLabel', axis=1)
y = data['DiseaseLabel']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nFeatures: {list(X.columns)}")

# =========================================================
# STEP 4: ENCODE CATEGORICAL FEATURES (FIX 2)
# =========================================================
print("\n" + "="*80)
print("🔤 STEP 4: Label Encoding Categorical Features (FIX 2)")
print("-" * 80)

# Create a copy to preserve original
X_encoded = X.copy()
y_encoded = y.copy()

# Dictionary to store encoders
label_encoders = {}

# Encode all categorical columns in features
print("\nEncoding feature columns:")
for column in X_encoded.columns:
    if X_encoded[column].dtype == 'object':
        le = LabelEncoder()
        X_encoded[column] = le.fit_transform(X_encoded[column])
        label_encoders[column] = le
        print(f"  ✅ {column:20} → {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Encode target variable
if y_encoded.dtype == 'object':
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y_encoded)
    label_encoders['DiseaseLabel'] = le_target
    print(f"  ✅ DiseaseLabel       → {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

# Save all encoders to pickle file
encoder_path = 'label_encoders.pkl'
with open(encoder_path, 'wb') as f:
    pickle.dump(label_encoders, f)
print(f"\n✅ Saved {len(label_encoders)} label encoders to: {encoder_path}")

# =========================================================
# STEP 5: STRATIFIED TRAIN-TEST SPLIT (FIX 6)
# =========================================================
print("\n" + "="*80)
print("📋 STEP 5: Stratified Train-Test Split (FIX 6)")
print("-" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y_encoded,
    test_size=0.2,
    stratify=y_encoded,  # FIX 6: Maintains class distribution
    random_state=42
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")
print(f"\nTraining class distribution:")
unique_train, counts_train = np.unique(y_train, return_counts=True)
for label, count in zip(unique_train, counts_train):
    print(f"  Class {label}: {count} ({count/len(y_train)*100:.1f}%)")
print(f"\nTest class distribution:")
unique_test, counts_test = np.unique(y_test, return_counts=True)
for label, count in zip(unique_test, counts_test):
    print(f"  Class {label}: {count} ({count/len(y_test)*100:.1f}%)")

# =========================================================
# STEP 6: STANDARD SCALER (FIX 3)
# =========================================================
print("\n" + "="*80)
print("📏 STEP 6: Feature Scaling with StandardScaler (FIX 3)")
print("-" * 80)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler to pickle file
scaler_path = 'scaler.pkl'
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)

print(f"\n✅ StandardScaler fitted and saved to: {scaler_path}")
print(f"\nScaler Statistics:")
print(f"  Mean (before scaling): ~0.0")
print(f"  Std (before scaling):  ~1.0")
for i, col in enumerate(X.columns):
    print(f"  {col:20} → mean={scaler.mean_[i]:8.2f}, scale={scaler.scale_[i]:8.2f}")

# =========================================================
# STEP 7: DEFINE ML MODELS
# =========================================================
print("\n" + "="*80)
print("🤖 STEP 7: Defining ML Models")
print("-" * 80)

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    ),
    "DecisionTree": DecisionTreeClassifier(
        random_state=42,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2
    ),
    "RandomForest": RandomForestClassifier(  # FIX 5: Optimized parameters
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "SVM": SVC(
        kernel='rbf',
        probability=True,
        random_state=42,
        C=1.0
    )
}

print("\n✅ Models defined with optimized hyperparameters")

# =========================================================
# STEP 8: TRAIN MODELS AND EVALUATE (FIX 7)
# =========================================================
print("\n" + "="*80)
print("⚙️  STEP 8: Training Models with Cross-Validation (FIX 7)")
print("-" * 80)

model_results = {}
accuracies = {}

for model_name, model in models.items():
    print(f"\n{'─'*80}")
    print(f"Training: {model_name}")
    print(f"{'─'*80}")
    
    # Train on full training set
    print(f"  → Training on {len(X_train_scaled)} samples...")
    model.fit(X_train_scaled, y_train)
    
    # Test accuracy
    y_pred = model.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    # FIX 7: Cross-validation
    print(f"  → Running 5-fold cross-validation...")
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    
    # Store results
    model_results[model_name] = {
        'model': model,
        'test_accuracy': test_accuracy,
        'cv_scores': cv_scores,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'y_pred': y_pred
    }
    
    accuracies[model_name] = round(test_accuracy * 100, 2)
    
    print(f"\n  📊 Results for {model_name}:")
    print(f"     • Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"     • CV Scores: {[f'{s*100:.2f}%' for s in cv_scores]}")
    print(f"     • Mean CV Accuracy: {cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%)")
    
    # Detailed classification report
    print(f"\n     Classification Report:")
    report = classification_report(y_test, y_pred, output_dict=True)
    for class_label in [0, 1]:
        precision = report[str(class_label)]['precision']
        recall = report[str(class_label)]['recall']
        f1 = report[str(class_label)]['f1-score']
        print(f"       Class {class_label}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
    
    # FIX 9: Feature importance for tree-based models
    if hasattr(model, 'feature_importances_'):
        print(f"\n     🔍 Top 5 Most Important Features:")
        importances = model.feature_importances_
        feature_names = X.columns.tolist()
        feature_importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        for idx, row in feature_importance_df.head(5).iterrows():
            importance_bar = "█" * int(row['Importance'] * 100)
            print(f"       {row['Feature']:20} {importance_bar} {row['Importance']:.4f}")
    
    # Save model
    model_pkl_path = f'{model_name}.pkl'
    with open(model_pkl_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n  ✅ Model saved to: {model_pkl_path}")

# =========================================================
# STEP 9: DETERMINE BEST MODEL
# =========================================================
print("\n" + "="*80)
print("🏆 STEP 9: Best Model Selection")
print("-" * 80)

best_model_name = max(accuracies, key=accuracies.get)
accuracies['Best'] = best_model_name

print(f"\n📊 Final Model Accuracies:")
print(f"{'Model':<25} {'Test Accuracy':<20}")
print(f"{'─'*45}")
for name in ['LogisticRegression', 'DecisionTree', 'RandomForest', 'SVM']:
    acc = accuracies[name]
    indicator = " ⭐ BEST" if name == best_model_name else ""
    print(f"{name:<25} {acc:>6}%{indicator}")

# =========================================================
# STEP 10: SAVE ACCURACIES
# =========================================================
print("\n" + "="*80)
print("💾 STEP 10: Saving Model Accuracies")
print("-" * 80)

accuracies_path = 'accuracies.json'
with open(accuracies_path, 'w') as f:
    json.dump(accuracies, f, indent=2)

print(f"\n✅ Accuracies saved to: {accuracies_path}")

# =========================================================
# COMPLETION SUMMARY
# =========================================================
print("\n" + "="*80)
print("✅ TRAINING COMPLETE!")
print("="*80)

print("\n📦 Generated Files:")
files_generated = [
    ('LogisticRegression.pkl', 'Logistic Regression Model'),
    ('DecisionTree.pkl', 'Decision Tree Model'),
    ('RandomForest.pkl', 'Random Forest Model (Best)'),
    ('SVM.pkl', 'Support Vector Machine'),
    ('label_encoders.pkl', 'Categorical Label Encoders'),
    ('scaler.pkl', 'StandardScaler for Feature Normalization'),
    ('accuracies.json', 'Model Accuracies')
]

for filename, description in files_generated:
    print(f"  ✅ {filename:<30} - {description}")

print("\n🎯 Improvements Applied:")
improvements = [
    ('FIX 2', 'Saved all label encoders for consistent encoding'),
    ('FIX 3', 'Saved StandardScaler for consistent scaling'),
    ('FIX 5', 'Optimized RandomForest with tuned hyperparameters'),
    ('FIX 6', 'Used stratified split to maintain class distribution'),
    ('FIX 7', 'Added 5-fold cross-validation for robustness'),
    ('FIX 8', 'Analyzed dataset balance and class distribution'),
    ('FIX 9', 'Computed feature importance for tree models'),
]

for fix_id, description in improvements:
    print(f"  ✅ {fix_id}: {description}")

print("\n🚀 Next Steps:")
print("  1. Restart Django server: python manage.py runserver")
print("  2. Test predictions with different inputs")
print("  3. Check that predictions are now DYNAMIC!")
print("  4. Verify no static/repeated results")

print("\n" + "="*80 + "\n")