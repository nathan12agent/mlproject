"""
Simple Disease Predictor - Educational ML Application

This application demonstrates supervised machine learning for medical diagnosis,
inspired by the research paper "Personalized medical recommendation system with 
machine learning" by Basma M. Hassan and Shahd Mohamed Elagamy (2025).

The paper achieved 97.75% accuracy using Support Vector Classifier (SVC) with 
RBF kernel on disease-symptom datasets. This simplified implementation targets 
90%+ accuracy while maintaining code clarity for educational purposes.

Key ML Techniques (from Hassan & Elagamy 2025):
- Support Vector Classifier with RBF kernel for multi-class classification
- StandardScaler for feature normalization
- SMOTE for handling class imbalance
- Train-test split for model validation

Dataset: Kaggle disease-symptom dataset (41 diseases, ~4920 samples)
"""

import warnings
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import tkinter as tk
from tkinter import Text, Label, Entry, Button

# Suppress unnecessary warnings for cleaner output
warnings.filterwarnings('ignore')

def load_datasets():
    """
    Load disease-symptom and precaution datasets.
    
    Returns:
        tuple: (symptoms_df, precautions_df)
        - symptoms_df: DataFrame with symptom columns and 'prognosis' column
        - precautions_df: DataFrame with 'Disease' and 4 precaution columns
    
    Raises:
        FileNotFoundError: If dataset files are missing
    """
    try:
        # Load the main symptom-disease dataset
        symptoms_df = pd.read_csv('dataset.csv')
        print(f"✓ Loaded dataset.csv - Shape: {symptoms_df.shape}")
        
        # Load the precautions dataset
        precautions_df = pd.read_csv('symptom_precaution.csv')
        print(f"✓ Loaded symptom_precaution.csv - Shape: {precautions_df.shape}")
        
        # Validate the number of unique diseases
        unique_diseases = symptoms_df['prognosis'].nunique()
        print(f"✓ Found {unique_diseases} unique diseases in dataset")
        
        # Validate that we have exactly 41 diseases as expected
        if unique_diseases != 41:
            print(f"⚠ Warning: Expected 41 diseases, found {unique_diseases}")
        else:
            print("✓ Dataset validation passed: 41 unique diseases confirmed")
        
        return symptoms_df, precautions_df
        
    except FileNotFoundError as e:
        error_msg = f"Error: Required dataset file not found - {e.filename}\n"
        error_msg += "Please ensure 'dataset.csv' and 'symptom_precaution.csv' are in the same folder."
        print(error_msg)
        raise
def preprocess_data(df):
    """
    Preprocess dataset for model training.
    
    Args:
        df: DataFrame with symptoms and prognosis
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, feature_names)
        - X_train, X_test: Scaled and balanced feature arrays
        - y_train, y_test: Target labels
        - scaler: Fitted StandardScaler instance
        - feature_names: List of symptom column names
    """
    # Separate features (X) from target (y) by dropping 'prognosis' column
    X = df.drop('prognosis', axis=1)
    y = df['prognosis']
    
    # Store feature names for later use in prediction
    feature_names = X.columns.tolist()
    
    # Split into train/test sets (80/20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Fit StandardScaler on X_train only to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Transform X_test using the fitted scaler
    X_test_scaled = scaler.transform(X_test)
    
    # Apply SMOTE to balance training data (random_state=42)
    # SMOTE is applied after train-test split to avoid data leakage
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
    
    print(f"✓ Data preprocessing complete:")
    print(f"  - Training samples: {X_train_balanced.shape[0]} (after SMOTE)")
    print(f"  - Test samples: {X_test_scaled.shape[0]}")
    print(f"  - Features: {len(feature_names)}")
    
    return X_train_balanced, X_test_scaled, y_train_balanced, y_test, scaler, feature_names

def train_model(X_train, y_train, X_test, y_test):
    """
    Train SVC model and evaluate performance.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
    
    Returns:
        SVC: Trained model instance
    
    Side Effects:
        Prints accuracy score and classification report
    """
    # SVC with RBF kernel used in Hassan & Elagamy paper achieved 97.75% accuracy
    # Initialize SVC with RBF kernel, probability estimation enabled, and random_state for reproducibility
    model = SVC(kernel='rbf', probability=True, random_state=42)
    
    print("Training SVC model with RBF kernel...")
    
    # Fit model on training data
    model.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = model.predict(X_test)
    
    # Calculate and print accuracy score
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n✓ Model training complete!")
    print(f"  Accuracy: {accuracy * 100:.2f}%")
    
    # Print classification report (precision, recall, F1-score)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    return model

def predict_disease(symptoms_list, model, scaler, feature_names):
    """
    Predict disease from list of symptom names.
    
    Args:
        symptoms_list: List of symptom strings (e.g., ['itching', 'skin_rash'])
        model: Trained SVC model
        scaler: Fitted StandardScaler
        feature_names: List of all symptom names in training order
    
    Returns:
        tuple: (disease_name, confidence_percentage)
        - disease_name: Predicted disease string
        - confidence_percentage: Float between 0-100
    """
    # Create zero vector of length = len(feature_names)
    feature_vector = np.zeros(len(feature_names))
    
    # Convert symptoms_list to lowercase for case-insensitive matching
    symptoms_lower = [symptom.strip().lower() for symptom in symptoms_list]
    
    # Iterate through feature_names and set vector[i]=1 where feature_names[i] matches
    for i, feature_name in enumerate(feature_names):
        if feature_name.lower() in symptoms_lower:
            feature_vector[i] = 1
    
    # Reshape vector to (1, -1) for prediction
    feature_vector = feature_vector.reshape(1, -1)
    
    # Apply scaler.transform()
    feature_vector_scaled = scaler.transform(feature_vector)
    
    # Get prediction using model.predict()
    disease_name = model.predict(feature_vector_scaled)[0]
    
    # Get probabilities using model.predict_proba()
    probabilities = model.predict_proba(feature_vector_scaled)
    
    # Calculate confidence as max(probabilities) * 100
    confidence_percentage = np.max(probabilities) * 100
    
    return disease_name, confidence_percentage

def get_precautions(disease_name, precautions_df):
    """
    Get precautionary recommendations for a disease.
    
    Args:
        disease_name: String name of disease
        precautions_df: DataFrame with disease precautions
    
    Returns:
        list: Four precaution strings (or "N/A" for missing values)
    """
    # Look up disease in precautions_df['Disease'] column
    disease_row = precautions_df[precautions_df['Disease'] == disease_name]
    
    # Handle case where disease not found
    if disease_row.empty:
        return ["N/A", "N/A", "N/A", "N/A"]
    
    # Extract 4 precaution columns (Precaution_1 through Precaution_4)
    precautions = []
    for i in range(1, 5):
        precaution_col = f'Precaution_{i}'
        precaution_value = disease_row.iloc[0][precaution_col]
        
        # Replace NaN/None values with "N/A"
        if pd.isna(precaution_value):
            precautions.append("N/A")
        else:
            precautions.append(str(precaution_value))
    
    return precautions

def run_console_mode(model, scaler, feature_names, precautions_df):
    """
    Run interactive console mode for predictions.
    
    Args:
        model: Trained SVC model
        scaler: Fitted StandardScaler
        feature_names: List of symptom names
        precautions_df: DataFrame with precautions
    
    Side Effects:
        Loops until user types 'exit'
        Prints predictions and precautions to console
    """
    # Print welcome message and instructions
    print("\n" + "="*60)
    print("  Simple Disease Predictor - Console Mode")
    print("="*60)
    print("\nWelcome! Enter your symptoms to get a disease prediction.")
    print("Separate multiple symptoms with commas.")
    print("Type 'exit' to quit.\n")
    print("Demo only – not real medical advice")
    print("-"*60 + "\n")
    
    # Start infinite loop
    while True:
        # Prompt for input
        user_input = input("Enter symptoms (comma-separated) or 'exit': ").strip()
        
        # Check for exit command and break loop
        if user_input.lower() == 'exit':
            print("\nThank you for using Simple Disease Predictor. Goodbye!")
            break
        
        # Handle empty input gracefully
        if not user_input:
            print("⚠ Please enter at least one symptom.\n")
            continue
        
        # Parse input by splitting on commas and stripping whitespace
        symptoms_list = [symptom.strip() for symptom in user_input.split(',')]
        
        # Filter out empty strings after stripping
        symptoms_list = [s for s in symptoms_list if s]
        
        if not symptoms_list:
            print("⚠ Please enter at least one symptom.\n")
            continue
        
        # Call predict_disease() with parsed symptoms
        disease_name, confidence = predict_disease(symptoms_list, model, scaler, feature_names)
        
        # Call get_precautions() with predicted disease
        precautions = get_precautions(disease_name, precautions_df)
        
        # Format and print: disease name, confidence %, precautions list
        print("\n" + "-"*60)
        print(f"Predicted Disease: {disease_name}")
        print(f"Confidence: {confidence:.2f}%")
        print("\nRecommended Precautions:")
        for i, precaution in enumerate(precautions, 1):
            print(f"  {i}. {precaution}")
        print("-"*60 + "\n")

def run_gui_mode(model, scaler, feature_names, precautions_df):
    """
    Launch Tkinter GUI for predictions.
    
    Args:
        model: Trained SVC model
        scaler: Fitted StandardScaler
        feature_names: List of symptom names
        precautions_df: DataFrame with precautions
    
    Side Effects:
        Creates and runs Tkinter mainloop
    """
    # Create Tkinter root window with title
    root = tk.Tk()
    root.title("Simple Disease Predictor")
    root.geometry("600x500")
    root.resizable(False, False)
    
    # Add Label: "Enter symptoms (comma-separated):"
    label_instruction = Label(root, text="Enter symptoms (comma-separated):", font=("Arial", 12))
    label_instruction.pack(pady=(20, 5))
    
    # Add Entry widget for symptom input
    entry_symptoms = Entry(root, width=50, font=("Arial", 11))
    entry_symptoms.pack(pady=5)
    
    # Add Text widget for displaying results
    text_results = Text(root, height=15, width=70, font=("Arial", 10), wrap=tk.WORD)
    text_results.pack(pady=10)
    
    # Implement predict button handler
    def on_predict():
        """Handler for Predict button click"""
        # Get text from Entry widget
        user_input = entry_symptoms.get().strip()
        
        # Clear previous results
        text_results.delete(1.0, tk.END)
        
        # Handle empty input
        if not user_input:
            text_results.insert(tk.END, "⚠ Please enter at least one symptom.")
            return
        
        # Parse input by splitting on commas and stripping whitespace
        symptoms_list = [symptom.strip() for symptom in user_input.split(',')]
        symptoms_list = [s for s in symptoms_list if s]
        
        if not symptoms_list:
            text_results.insert(tk.END, "⚠ Please enter at least one symptom.")
            return
        
        # Call predict_disease() and get_precautions()
        disease_name, confidence = predict_disease(symptoms_list, model, scaler, feature_names)
        precautions = get_precautions(disease_name, precautions_df)
        
        # Format results in Text widget
        result_text = f"Predicted Disease: {disease_name}\n"
        result_text += f"Confidence: {confidence:.2f}%\n\n"
        result_text += "Recommended Precautions:\n"
        for i, precaution in enumerate(precautions, 1):
            result_text += f"  {i}. {precaution}\n"
        
        text_results.insert(tk.END, result_text)
    
    # Add Button: "Predict" with command handler
    button_predict = Button(root, text="Predict", command=on_predict, 
                           font=("Arial", 12, "bold"), bg="#4CAF50", fg="white",
                           padx=20, pady=5)
    button_predict.pack(pady=10)
    
    # Add disclaimer Label
    label_disclaimer = Label(root, text="Demo only – not real medical advice", 
                            font=("Arial", 9, "italic"), fg="gray")
    label_disclaimer.pack(pady=(5, 20))
    
    # Start mainloop()
    root.mainloop()


def main():
    """
    Main execution flow for the Simple Disease Predictor.
    
    Side Effects:
        Loads data, trains model, and launches console or GUI mode
    """
    # Configuration flag: Set to True to use GUI mode, False for console mode
    USE_GUI = True
    
    print("\n" + "="*60)
    print("  Simple Disease Predictor")
    print("  Based on Hassan & Elagamy (2025) ML Research")
    print("="*60 + "\n")
    
    # Load datasets
    print("Step 1: Loading datasets...")
    symptoms_df, precautions_df = load_datasets()
    
    # Preprocess data
    print("\nStep 2: Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(symptoms_df)
    
    # Train model
    print("\nStep 3: Training model...")
    model = train_model(X_train, y_train, X_test, y_test)
    
    # Print success message
    print("\n" + "="*60)
    print("✓ Model training successful!")
    print("  Ready for predictions")
    print("="*60)
    
    # Launch appropriate mode based on USE_GUI flag
    if USE_GUI:
        print("\nLaunching GUI mode...")
        run_gui_mode(model, scaler, feature_names, precautions_df)
    else:
        run_console_mode(model, scaler, feature_names, precautions_df)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Program terminated due to error.")
