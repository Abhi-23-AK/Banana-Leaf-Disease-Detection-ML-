"""
BANANA LEAF DISEASE DETECTION - PREDICTION VIEWS
Complete ML pipeline with proper preprocessing, encoding, and scaling
"""

from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login, logout

import pickle
import json
import numpy as np

# =========================================================
# LOAD ALL ML MODELS
# =========================================================
all_models = {}
for name in ['LogisticRegression', 'DecisionTree', 'RandomForest', 'SVM']:
    try:
        model_path = f'app/ml_models/{name}.pkl'
        with open(model_path, 'rb') as f:
            all_models[name] = pickle.load(f)
        print(f"✅ Loaded {name}")
    except Exception as e:
        print(f"❌ Error loading {name}: {e}")

model = all_models.get('RandomForest')

# =========================================================
# LOAD LABEL ENCODERS (FIX 2) - USE SAVED ENCODERS
# =========================================================
label_encoders = {}
try:
    with open('app/ml_models/label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    print(f"✅ Loaded {len(label_encoders)} label encoders")
except FileNotFoundError:
    print("⚠️  label_encoders.pkl NOT FOUND! Please retrain models.")
except Exception as e:
    print(f"❌ Error loading label encoders: {e}")

# =========================================================
# LOAD STANDARD SCALER (FIX 3) - USE SAVED SCALER
# =========================================================
scaler = None
try:
    with open('app/ml_models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print(f"✅ Loaded StandardScaler")
except FileNotFoundError:
    print("⚠️  scaler.pkl NOT FOUND! Please retrain models.")
except Exception as e:
    print(f"❌ Error loading scaler: {e}")

# =========================================================
# LOAD MODEL ACCURACIES (FIX 13)
# =========================================================
model_accuracies = {}
try:
    with open('app/ml_models/accuracies.json', 'r') as f:
        model_accuracies = json.load(f)
    print(f"✅ Loaded model accuracies")
except Exception as e:
    print(f"❌ Error loading accuracies: {e}")


# =========================================================
# LOGIN PAGE
# =========================================================
def login_page(request):
    """User login view"""
    message = ""

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '').strip()

        if not username or not password:
            message = "❌ Please enter both username and password"
        else:
            user = authenticate(request, username=username, password=password)
            if user is not None:
                login(request, user)
                return redirect('home')
            else:
                message = "❌ Invalid Username or Password"

    return render(request, 'login.html', {'message': message})


# =========================================================
# REGISTER PAGE
# =========================================================
def register_page(request):
    """User registration view"""
    message = ""
    
    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '').strip()

        if not username or not password:
            message = "❌ Please enter both username and password"
        elif User.objects.filter(username=username).exists():
            message = "❌ User already exists"
        else:
            User.objects.create_user(username=username, password=password)
            return redirect('login')

    return render(request, 'register.html', {'message': message})


# =========================================================
# LOGOUT PAGE
# =========================================================
def logout_page(request):
    """User logout view"""
    logout(request)
    return redirect('login')


# =========================================================
# HOME PAGE - MAIN PREDICTION PAGE
# =========================================================
def home(request):
    """
    Main disease prediction view with complete ML pipeline.
    Matches training pipeline exactly.
    """
    
    # Initialize variables
    prediction_done = False  # FIX 11
    result = None
    healthy_prob = None
    unhealthy_prob = None
    error_message = None
    success_message = None
    
    context_logistic = "N/A"
    context_decision = "N/A"
    context_random = "N/A"
    context_svm = "N/A"
    context_best = "N/A"

    # Handle prediction request
    if request.method == 'POST':
        try:
            # FIX 10: Validate inputs
            print("\n" + "="*80)
            print("🔮 PREDICTION REQUEST")
            print("="*80)
            
            try:
                leaf_length = float(request.POST.get('leaf_length', '').strip())
                leaf_width = float(request.POST.get('leaf_width', '').strip())
                spots = float(request.POST.get('spots', '').strip())
                moisture = float(request.POST.get('moisture', '').strip())
                humidity = float(request.POST.get('humidity', '').strip())
                temperature = float(request.POST.get('temperature', '').strip())
            except (ValueError, AttributeError):
                raise ValueError("❌ All numeric fields must contain valid numbers")

            # Validate ranges
            if leaf_length <= 0 or leaf_width <= 0:
                raise ValueError("❌ Leaf length and width must be positive")
            if not (0 <= moisture <= 100):
                raise ValueError("❌ Moisture must be 0-100%")
            if not (0 <= humidity <= 100):
                raise ValueError("❌ Humidity must be 0-100%")
            if temperature < -50 or temperature > 60:
                raise ValueError("❌ Temperature must be -50 to 60°C")

            # FIX 15: Print raw input for debugging
            print(f"\n📥 Raw Input:")
            print(f"   Leaf Length: {leaf_length} cm")
            print(f"   Leaf Width: {leaf_width} cm")
            print(f"   Spots: {spots}")
            print(f"   Moisture: {moisture}%")
            print(f"   Humidity: {humidity}%")
            print(f"   Temperature: {temperature}°C")

            # FIX 2: Encode categorical inputs using SAVED encoders
            # This is CRITICAL for matching training pipeline
            print(f"\n🔤 Encoding Categorical Features (using saved encoders):")
            
            colour_input = request.POST.get('colour', '').strip()
            texture_input = request.POST.get('texture', '').strip()
            soil_input = request.POST.get('soil', '').strip()
            
            print(f"   Colour: {colour_input}")
            print(f"   Texture: {texture_input}")
            print(f"   Soil: {soil_input}")
            
            # Check if encoders are loaded
            if not label_encoders:
                raise Exception("❌ Encoders not loaded! Please retrain models.")
            
            # Use saved encoders (MATCHING TRAINING PIPELINE)
            try:
                colour = label_encoders['ColorIntensity'].transform([colour_input])[0]
                texture = label_encoders['Texture'].transform([texture_input])[0]
                soil = label_encoders['SoilType'].transform([soil_input])[0]
                print(f"   ✅ Encoded: colour={colour}, texture={texture}, soil={soil}")
            except (KeyError, ValueError) as e:
                raise ValueError(f"❌ Invalid categorical value or encoder missing")

            # Prepare feature array in EXACT training order
            # Order must match training: LeafLength, LeafWidth, ColorIntensity, SpotsPresent, MoistureLevel, Texture, Humidity, Temperature, SoilType
            print(f"\n📊 Feature Array (training order):")
            feature_array = np.array([[
                leaf_length,      # LeafLength(cm)
                leaf_width,       # LeafWidth(cm)
                colour,           # ColorIntensity (encoded)
                spots,            # SpotsPresent
                moisture,         # MoistureLevel(%)
                texture,          # Texture (encoded)
                humidity,         # Humidity(%)
                temperature,      # Temperature(°C)
                soil              # SoilType (encoded)
            ]])
            
            print(f"   {feature_array[0]}")

            # FIX 3: Scale features using SAVED StandardScaler
            # This is CRITICAL - without scaling, predictions are wrong
            print(f"\n📏 Applying StandardScaler (training pipeline):")
            
            if scaler is None:
                raise Exception("❌ Scaler not loaded! Please retrain models.")
            
            print(f"   Before: {feature_array[0]}")
            feature_array_scaled = scaler.transform(feature_array)
            print(f"   After:  {feature_array_scaled[0]}")

            # Make prediction
            print(f"\n🤖 Making Prediction:")
            
            if model is None:
                raise Exception("❌ Model not loaded! Please retrain models.")
            
            prediction = model.predict(feature_array_scaled)
            probability = model.predict_proba(feature_array_scaled)
            
            print(f"   Prediction class: {prediction[0]}")
            print(f"   Probabilities: {probability[0]}")

            # FIX 12: Calculate DYNAMIC results
            print(f"\n📈 Dynamic Results:")
            
            unhealthy_prob = round(probability[0][0] * 100, 2)
            healthy_prob = round(probability[0][1] * 100, 2)
            
            print(f"   Healthy: {healthy_prob}%")
            print(f"   Unhealthy: {unhealthy_prob}%")
            
            # Decode prediction using saved encoder
            le_disease = label_encoders.get('DiseaseLabel')
            if le_disease:
                result_text = le_disease.inverse_transform([prediction[0]])[0]
            else:
                result_text = "Healthy" if prediction[0] == 1 else "Unhealthy"
            
            if result_text.lower() == 'healthy':
                result = "✅ Healthy Banana Leaf"
            else:
                result = "⚠️ Unhealthy Banana Leaf"
            
            print(f"   Result: {result}")

            # FIX 13: Display REAL model accuracies (from training JSON)
            print(f"\n📊 Model Accuracies (Training Dataset):")
            context_logistic = f"{model_accuracies.get('LogisticRegression', 'N/A')}%"
            context_decision = f"{model_accuracies.get('DecisionTree', 'N/A')}%"
            context_random = f"{model_accuracies.get('RandomForest', 'N/A')}%"
            context_svm = f"{model_accuracies.get('SVM', 'N/A')}%"
            context_best = model_accuracies.get('Best', 'N/A')
            
            print(f"   LogisticRegression: {context_logistic}")
            print(f"   DecisionTree: {context_decision}")
            print(f"   RandomForest: {context_random}")
            print(f"   SVM: {context_svm}")
            print(f"   Best: {context_best}")

            prediction_done = True
            success_message = "✅ Prediction completed successfully!"
            print(f"\n{'='*80}\n✅ PREDICTION SUCCESSFUL\n{'='*80}\n")

        except ValueError as e:
            error_message = str(e)
            print(f"\n❌ {error_message}\n")
        except Exception as e:
            error_message = f"❌ Error: {str(e)}"
            print(f"\n❌ {error_message}\n")

    # Prepare context for template
    context = {
        'prediction_done': prediction_done,
        'result': result,
        'healthy_prob': healthy_prob,
        'unhealthy_prob': unhealthy_prob,
        'logistic': context_logistic,
        'decision': context_decision,
        'random': context_random,
        'svm': context_svm,
        'best': context_best,
        'error_message': error_message,
        'success_message': success_message,
    }

    return render(request, 'home.html', context)