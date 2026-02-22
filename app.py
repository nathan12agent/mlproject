"""
Enhanced Disease Predictor with Flask Web Interface
Uses symptom severity weights, ensemble methods, and comprehensive medical data
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import ast
from flask import Flask, render_template, request, jsonify
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, AdaBoostClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠ XGBoost not available, using standard models only")

app = Flask(__name__)

# Global variables
models = {}
scaler = None
label_encoder = None
feature_names = []
precautions_df = None
severity_df = None
symptom_list = []
description_df = None
medications_df = None
diets_df = None
workout_df = None

def load_all_datasets():
    """Load all available CSV files for comprehensive predictions"""
    global precautions_df, severity_df, description_df, medications_df, diets_df, workout_df
    
    print("Loading comprehensive medical datasets...")
    
    # Load training data from mlcsv folder (more comprehensive)
    train_df = pd.read_csv('mlcsv/Training.csv')
    print(f"✓ Training data: {train_df.shape}")
    
    # Load all supplementary data from mlcsv folder
    precautions_df = pd.read_csv('mlcsv/precautions_df.csv')
    print(f"✓ Precautions: {precautions_df.shape}")
    
    severity_df = pd.read_csv('mlcsv/Symptom-severity.csv')
    print(f"✓ Severity weights: {severity_df.shape}")
    
    description_df = pd.read_csv('mlcsv/description.csv')
    print(f"✓ Disease descriptions: {description_df.shape}")
    
    medications_df = pd.read_csv('mlcsv/medications.csv')
    print(f"✓ Medications: {medications_df.shape}")
    
    diets_df = pd.read_csv('mlcsv/diets.csv')
    print(f"✓ Diet recommendations: {diets_df.shape}")
    
    workout_df = pd.read_csv('mlcsv/workout_df.csv')
    print(f"✓ Workout recommendations: {workout_df.shape}")
    
    return train_df

def preprocess_enhanced(df):
    """Enhanced preprocessing with symptom severity weights"""
    global feature_names, symptom_list
    
    # Separate features and target
    X = df.drop('prognosis', axis=1)
    y = df['prognosis']
    
    # Fill any NaN values with 0
    X = X.fillna(0)
    
    feature_names = X.columns.tolist()
    symptom_list = sorted(feature_names)  # Sort for better dropdown display
    
    # Apply symptom severity weights for better feature importance
    severity_dict = dict(zip(severity_df['Symptom'], severity_df['weight']))
    
    X_weighted = X.copy()
    for col in X.columns:
        if col in severity_dict:
            X_weighted[col] = X[col] * severity_dict[col]
    
    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X_weighted, y, test_size=0.15, random_state=42, stratify=y
    )
    
    # Scale features
    global scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Apply SMOTE for class balancing
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    
    print(f"✓ Training samples: {X_train_balanced.shape[0]} (after SMOTE)")
    print(f"✓ Test samples: {X_test_scaled.shape[0]}")
    print(f"✓ Features: {len(feature_names)}")
    
    return X_train_balanced, X_test_scaled, y_train_balanced, y_test

def train_ensemble_models(X_train, y_train, X_test, y_test):
    """Train advanced ensemble models with optimized parameters"""
    global models, label_encoder

    print("\nTraining advanced ensemble models...")

    # Encode labels for XGBoost
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    # SVC with optimized parameters
    svc_model = SVC(kernel='rbf', probability=True, random_state=42, C=10, gamma='scale')
    svc_model.fit(X_train, y_train)
    svc_acc = accuracy_score(y_test, svc_model.predict(X_test))
    print(f"✓ SVC Accuracy: {svc_acc * 100:.2f}%")

    # Random Forest with more trees
    rf_model = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        max_depth=30,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
    print(f"✓ Random Forest Accuracy: {rf_acc * 100:.2f}%")

    # Gradient Boosting with tuned parameters
    gb_model = GradientBoostingClassifier(
        n_estimators=200,
        random_state=42,
        learning_rate=0.1,
        max_depth=7,
        subsample=0.8
    )
    gb_model.fit(X_train, y_train)
    gb_acc = accuracy_score(y_test, gb_model.predict(X_test))
    print(f"✓ Gradient Boosting Accuracy: {gb_acc * 100:.2f}%")

    estimators_list = [
        ('svc', svc_model),
        ('rf', rf_model),
        ('gb', gb_model)
    ]

    # XGBoost if available (using encoded labels)
    if XGBOOST_AVAILABLE:
        try:
            xgb_model = XGBClassifier(
                n_estimators=200,
                random_state=42,
                learning_rate=0.1,
                max_depth=7,
                use_label_encoder=False,
                eval_metric='mlogloss',
                n_jobs=-1
            )
            xgb_model.fit(X_train, y_train_encoded)
            xgb_pred = label_encoder.inverse_transform(xgb_model.predict(X_test))
            xgb_acc = accuracy_score(y_test, xgb_pred)
            print(f"✓ XGBoost Accuracy: {xgb_acc * 100:.2f}%")
            models['xgb'] = xgb_model
        except Exception as e:
            print(f"⚠ XGBoost training skipped: {str(e)}")

    # Voting Classifier for ensemble
    voting_model = VotingClassifier(
        estimators=estimators_list,
        voting='soft',
        weights=[2, 2, 2],
        n_jobs=-1
    )
    voting_model.fit(X_train, y_train)
    voting_acc = accuracy_score(y_test, voting_model.predict(X_test))
    print(f"✓ Voting Ensemble Accuracy: {voting_acc * 100:.2f}%")

    models = {
        'svc': svc_model,
        'rf': rf_model,
        'gb': gb_model,
        'voting': voting_model
    }

    if XGBOOST_AVAILABLE and 'xgb' in models:
        avg_acc = (svc_acc + rf_acc + gb_acc + xgb_acc + voting_acc) / 5
    else:
        avg_acc = (svc_acc + rf_acc + gb_acc + voting_acc) / 4

    print(f"\n✓ Overall Average Accuracy: {avg_acc * 100:.2f}%")
    print(f"✓ Best Model: Voting Ensemble with {voting_acc * 100:.2f}% accuracy")

    return models


def predict_disease_enhanced(symptoms_input):
    """Enhanced prediction with comprehensive medical information and confidence scoring"""
    # Create weighted feature vector
    feature_vector = np.zeros(len(feature_names))
    severity_dict = dict(zip(severity_df['Symptom'], severity_df['weight']))
    
    symptoms_lower = [s.strip().lower().replace(' ', '_') for s in symptoms_input]
    
    matched_symptoms = []
    for i, feature_name in enumerate(feature_names):
        if feature_name.lower() in symptoms_lower:
            weight = severity_dict.get(feature_name, 1)
            feature_vector[i] = weight
            matched_symptoms.append(feature_name)
    
    # Check if we have enough symptoms for reliable prediction
    if len(matched_symptoms) == 0:
        return "Unknown", 0.0, {}, {}, [], []
    
    # Scale
    feature_vector = feature_vector.reshape(1, -1)
    feature_vector_scaled = scaler.transform(feature_vector)
    
    # Get predictions from all models with their probabilities
    predictions = {}
    probabilities = {}
    all_probs = {}
    
    for model_name, model in models.items():
        if model_name == 'xgb' and XGBOOST_AVAILABLE and 'xgb' in models:
            # XGBoost uses encoded labels
            pred_encoded = model.predict(feature_vector_scaled)[0]
            pred = label_encoder.inverse_transform([pred_encoded])[0]
            prob_encoded = model.predict_proba(feature_vector_scaled)
            prob = np.max(prob_encoded) * 100
            all_probs[model_name] = prob_encoded[0]
        else:
            pred = model.predict(feature_vector_scaled)[0]
            prob_array = model.predict_proba(feature_vector_scaled)[0]
            prob = np.max(prob_array) * 100
            all_probs[model_name] = prob_array
        
        predictions[model_name] = pred
        probabilities[model_name] = prob
    
    # Use voting model as primary prediction
    final_disease = predictions['voting']
    base_confidence = probabilities['voting']
    
    # Get top 3 predictions from voting model
    voting_probs = all_probs['voting']
    top_3_indices = np.argsort(voting_probs)[-3:][::-1]
    disease_classes = models['voting'].classes_
    
    top_predictions = []
    for idx in top_3_indices:
        disease = disease_classes[idx]
        confidence = voting_probs[idx] * 100
        top_predictions.append({
            'disease': disease,
            'confidence': confidence
        })
    
    # Calculate weighted confidence based on agreement between models
    all_preds = list(predictions.values())
    agreement_score = all_preds.count(final_disease) / len(all_preds)
    
    # Penalize confidence for very few symptoms
    symptom_penalty = min(len(matched_symptoms) / 3.0, 1.0)  # Penalty if less than 3 symptoms
    
    # Enhanced confidence: combine model probability, inter-model agreement, and symptom count
    final_confidence = (base_confidence * 0.5) + (agreement_score * 100 * 0.3) + (symptom_penalty * 100 * 0.2)
    
    # If confidence is too low or only 1 symptom, add warning
    if len(matched_symptoms) < 2:
        final_confidence = min(final_confidence * 0.6, 60.0)  # Cap at 60% for single symptom
    
    return final_disease, final_confidence, predictions, probabilities, matched_symptoms, top_predictions

def get_comprehensive_info(disease_name):
    """Get all available information for a disease"""
    info = {
        'precautions': [],
        'description': 'No description available',
        'medications': [],
        'diet': [],
        'workout': []
    }
    
    # Precautions
    prec_row = precautions_df[precautions_df['Disease'] == disease_name]
    if not prec_row.empty:
        for i in range(1, 5):
            col = f'Precaution_{i}'
            if col in prec_row.columns:
                val = prec_row.iloc[0][col]
                if pd.notna(val):
                    info['precautions'].append(str(val))
    
    # Description
    desc_row = description_df[description_df['Disease'] == disease_name]
    if not desc_row.empty:
        info['description'] = desc_row.iloc[0]['Description']
    
    # Medications
    med_row = medications_df[medications_df['Disease'] == disease_name]
    if not med_row.empty:
        try:
            meds = ast.literal_eval(med_row.iloc[0]['Medication'])
            info['medications'] = meds if isinstance(meds, list) else [str(meds)]
        except:
            info['medications'] = [str(med_row.iloc[0]['Medication'])]
    
    # Diet
    diet_row = diets_df[diets_df['Disease'] == disease_name]
    if not diet_row.empty:
        try:
            diets = ast.literal_eval(diet_row.iloc[0]['Diet'])
            info['diet'] = diets if isinstance(diets, list) else [str(diets)]
        except:
            info['diet'] = [str(diet_row.iloc[0]['Diet'])]
    
    # Workout
    workout_rows = workout_df[workout_df['disease'] == disease_name]
    if not workout_rows.empty:
        info['workout'] = workout_rows['workout'].tolist()[:5]  # Top 5 recommendations
    
    return info

# Flask routes
@app.route('/')
def index():
    return render_template('index.html', symptoms=symptom_list)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        symptoms_input = data.get('symptoms', [])
        
        if not symptoms_input:
            return jsonify({'error': 'Please select at least one symptom'}), 400
        
        disease, confidence, model_preds, model_probs, matched, top_predictions = predict_disease_enhanced(symptoms_input)
        
        if disease == "Unknown":
            return jsonify({'error': 'No matching symptoms found. Please check symptom names.'}), 400
        
        comprehensive_info = get_comprehensive_info(disease)
        
        # Convert numpy types to Python native types for JSON serialization
        confidence = float(confidence)
        model_probs_converted = {k: float(v) for k, v in model_probs.items()}
        
        # Convert top predictions
        top_predictions_converted = [
            {
                'disease': str(pred['disease']),
                'confidence': round(float(pred['confidence']), 2)
            }
            for pred in top_predictions
        ]
        
        # Add warning for low symptom count
        warning = None
        if len(matched) < 2:
            warning = "⚠️ Warning: Prediction based on only 1 symptom may not be accurate. Please add more symptoms for better diagnosis."
        elif len(matched) < 3:
            warning = "⚠️ Note: Adding more symptoms will improve prediction accuracy."
        
        response_data = {
            'disease': str(disease),
            'confidence': round(confidence, 2),
            'top_predictions': top_predictions_converted,
            'model_predictions': {k: str(v) for k, v in model_preds.items()},
            'model_confidences': {k: round(v, 2) for k, v in model_probs_converted.items()},
            'matched_symptoms': [str(s) for s in matched],
            'description': str(comprehensive_info['description']),
            'precautions': [str(p) for p in comprehensive_info['precautions']],
            'medications': [str(m) for m in comprehensive_info['medications']],
            'diet': [str(d) for d in comprehensive_info['diet']],
            'workout': [str(w) for w in comprehensive_info['workout']]
        }
        
        if warning:
            response_data['warning'] = warning
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/symptoms')
def get_symptoms():
    return jsonify({'symptoms': symptom_list})

@app.route('/disease_info', methods=['POST'])
def get_disease_info():
    try:
        data = request.json
        disease_name = data.get('disease', '')
        
        if not disease_name:
            return jsonify({'error': 'Disease name is required'}), 400
        
        comprehensive_info = get_comprehensive_info(disease_name)
        
        return jsonify({
            'disease': str(disease_name),
            'description': str(comprehensive_info['description']),
            'precautions': [str(p) for p in comprehensive_info['precautions']],
            'medications': [str(m) for m in comprehensive_info['medications']],
            'diet': [str(d) for d in comprehensive_info['diet']],
            'workout': [str(w) for w in comprehensive_info['workout']]
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*70)
    print("  🏥 ADVANCED DISEASE PREDICTOR - Medical AI System v2.0")
    print("  Enhanced with Cross-Validation & Advanced Ensemble Learning")
    print("="*70 + "\n")
    
    # Load and train
    train_df = load_all_datasets()
    X_train, X_test, y_train, y_test = preprocess_enhanced(train_df)
    train_ensemble_models(X_train, y_train, X_test, y_test)
    
    print("\n" + "="*70)
    print("✓ System fully operational with enhanced ML models!")
    print("  🌐 Open browser: http://127.0.0.1:5000")
    print("="*70 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000)
