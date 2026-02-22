# Implementation Plan: Simple Disease Predictor

## Overview

This implementation plan breaks down the Simple Disease Predictor into discrete coding tasks. The system will be implemented as a single Python file (disease_predictor_simple.py) following a linear pipeline: data loading → preprocessing → training → prediction → recommendation. Each task builds incrementally, with property-based tests integrated close to their corresponding implementations to catch errors early.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create disease_predictor_simple.py file
  - Add imports: pandas, numpy, sklearn (SVC, train_test_split, accuracy_score, classification_report, StandardScaler), imblearn (SMOTE), tkinter, warnings
  - Add module-level docstring explaining connection to Hassan & Elagamy 2025 paper
  - Set up warnings filter to suppress unnecessary warnings
  - _Requirements: 8.4_

- [ ] 2. Implement data loading functionality
  - [x] 2.1 Create load_datasets() function
    - Load dataset.csv using pandas.read_csv()
    - Load symptom_precaution.csv using pandas.read_csv()
    - Print dataset shapes and unique disease count
    - Validate 41 unique diseases in 'prognosis' column
    - Handle FileNotFoundError with clear error message
    - Return tuple of (symptoms_df, precautions_df)
    - _Requirements: 1.1, 1.2, 1.3, 1.5_
  
  - [ ]* 2.2 Write unit tests for data loading
    - Test successful loading with valid files
    - Test FileNotFoundError handling for missing files
    - Test validation of 41 unique diseases
    - _Requirements: 1.1, 1.2, 1.3, 1.5_

- [ ] 3. Implement data preprocessing pipeline
  - [x] 3.1 Create preprocess_data() function
    - Separate features (X) from target (y) by dropping 'prognosis' column
    - Split into train/test sets (80/20, random_state=42)
    - Fit StandardScaler on X_train only
    - Transform both X_train and X_test using fitted scaler
    - Apply SMOTE to balance training data (random_state=42)
    - Return (X_train, X_test, y_train, y_test, scaler, feature_names)
    - _Requirements: 2.1, 2.2, 2.3, 2.4_
  
  - [ ]* 3.2 Write property test for feature-target separation
    - **Property 1: Feature-Target Separation**
    - **Validates: Requirements 2.1**
    - Generate random DataFrames with 'prognosis' column
    - Verify X doesn't contain 'prognosis' and y contains only 'prognosis' values
    - Tag: *Feature: simple-disease-predictor, Property 1: Feature-target separation*
  
  - [ ]* 3.3 Write property test for StandardScaler normalization
    - **Property 2: StandardScaler Normalization**
    - **Validates: Requirements 2.2**
    - Generate random feature matrices
    - Apply StandardScaler and verify mean ≈ 0, std ≈ 1 (tolerance ±0.1)
    - Tag: *Feature: simple-disease-predictor, Property 2: StandardScaler normalization*
  
  - [ ]* 3.4 Write property test for SMOTE balancing
    - **Property 3: SMOTE Class Balancing**
    - **Validates: Requirements 2.3**
    - Generate imbalanced datasets with varying distributions
    - Verify max/min class ratio decreases after SMOTE
    - Tag: *Feature: simple-disease-predictor, Property 3: SMOTE class balancing*

- [ ] 4. Implement model training
  - [x] 4.1 Create train_model() function
    - Initialize SVC with kernel='rbf', probability=True, random_state=42
    - Fit model on X_train and y_train
    - Predict on X_test
    - Calculate and print accuracy score
    - Print classification report (precision, recall, F1-score)
    - Add comment: "SVC with RBF kernel used in Hassan & Elagamy paper achieved 97.75% accuracy"
    - Return trained model
    - _Requirements: 3.1, 3.2, 3.5_
  
  - [ ]* 4.2 Write unit test for model training
    - Test model trains successfully with sample data
    - Test model achieves minimum 90% accuracy on test set
    - Test model configuration (RBF kernel, probability enabled)
    - _Requirements: 3.1, 3.5_

- [x] 5. Checkpoint - Ensure core pipeline works
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement disease prediction
  - [x] 6.1 Create predict_disease() function
    - Accept parameters: symptoms_list (list of strings), model, scaler, feature_names
    - Create zero vector of length len(feature_names)
    - Iterate through symptoms_list, set vector[i]=1 where feature_names[i] matches (case-insensitive)
    - Silently ignore unrecognized symptoms
    - Reshape vector to (1, -1) for prediction
    - Apply scaler.transform()
    - Get prediction using model.predict()
    - Get probabilities using model.predict_proba()
    - Calculate confidence as max(probabilities) * 100
    - Return (disease_name, confidence_percentage)
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_
  
  - [ ]* 6.2 Write property test for feature vector construction
    - **Property 4: Feature Vector Construction**
    - **Validates: Requirements 4.1**
    - Generate random symptom lists and feature name lists
    - Verify vector length equals len(feature_names)
    - Verify 1s at correct indices, 0s elsewhere
    - Tag: *Feature: simple-disease-predictor, Property 4: Feature vector construction*
  
  - [ ]* 6.3 Write property test for prediction output validity
    - **Property 5: Prediction Output Validity**
    - **Validates: Requirements 4.3, 4.4**
    - Generate random valid feature vectors
    - Verify disease in known 41-disease set
    - Verify confidence in range [0.0, 100.0]
    - Tag: *Feature: simple-disease-predictor, Property 5: Prediction output validity*
  
  - [ ]* 6.4 Write property test for invalid symptom handling
    - **Property 6: Invalid Symptom Handling**
    - **Validates: Requirements 4.5**
    - Generate symptom lists with mix of valid and invalid names
    - Verify no exceptions raised
    - Verify prediction completes successfully
    - Tag: *Feature: simple-disease-predictor, Property 6: Invalid symptom handling*

- [ ] 7. Implement precaution recommendations
  - [x] 7.1 Create get_precautions() function
    - Accept parameters: disease_name, precautions_df
    - Look up disease in precautions_df['Disease'] column
    - Extract 4 precaution columns (Precaution_1 through Precaution_4)
    - Replace NaN/None values with "N/A"
    - Return list of 4 precaution strings
    - Handle case where disease not found (return ["N/A", "N/A", "N/A", "N/A"])
    - _Requirements: 5.1, 5.2, 5.3, 5.4_
  
  - [ ]* 7.2 Write property test for precaution output format
    - **Property 7: Precaution Output Format**
    - **Validates: Requirements 5.1, 5.2, 5.4**
    - Generate random disease names from precautions dataset
    - Verify returned list has exactly 4 string elements
    - Tag: *Feature: simple-disease-predictor, Property 7: Precaution output format*
  
  - [ ]* 7.3 Write property test for missing precaution handling
    - **Property 8: Missing Precaution Handling**
    - **Validates: Requirements 5.3**
    - Generate precaution DataFrames with random NaN values
    - Verify "N/A" appears for missing values
    - Tag: *Feature: simple-disease-predictor, Property 8: Missing precaution handling*

- [ ] 8. Implement console interface
  - [x] 8.1 Create run_console_mode() function
    - Accept parameters: model, scaler, feature_names, precautions_df
    - Print welcome message and instructions
    - Start infinite loop
    - Prompt: "Enter symptoms (comma-separated) or 'exit': "
    - Check for 'exit' command and break loop
    - Parse input by splitting on commas and stripping whitespace
    - Call predict_disease() with parsed symptoms
    - Call get_precautions() with predicted disease
    - Format and print: disease name, confidence %, precautions list
    - Handle empty input gracefully
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_
  
  - [ ]* 8.2 Write unit tests for console mode
    - Test exit command terminates loop
    - Test multiple predictions in sequence
    - Test empty input handling
    - _Requirements: 6.5, 6.6_

- [ ] 9. Implement optional GUI interface
  - [ ] 9.1 Create run_gui_mode() function
    - Accept parameters: model, scaler, feature_names, precautions_df
    - Create Tkinter root window with title "Simple Disease Predictor"
    - Add Label: "Enter symptoms (comma-separated):"
    - Add Entry widget for symptom input
    - Add Button: "Predict" with command handler
    - Add Text widget for displaying results (disease, confidence, precautions)
    - Add disclaimer Label: "Demo only – not real medical advice"
    - Implement predict button handler that calls predict_disease() and get_precautions()
    - Format results in Text widget
    - Start mainloop()
    - _Requirements: 7.1, 7.2, 7.3, 7.4_
  
  - [ ]* 9.2 Write unit test for GUI mode toggle
    - Test configuration flag controls which mode runs
    - _Requirements: 7.5_

- [ ] 10. Implement main execution flow
  - [x] 10.1 Create main() function
    - Add USE_GUI flag (default: False)
    - Call load_datasets() and handle errors
    - Call preprocess_data()
    - Call train_model()
    - Print success message with accuracy
    - Check USE_GUI flag
    - If False: call run_console_mode()
    - If True: call run_gui_mode()
    - _Requirements: 1.1, 1.2, 2.1, 2.2, 2.3, 3.1, 6.1, 7.5_
  
  - [x] 10.2 Add if __name__ == "__main__" block
    - Call main() function
    - Wrap in try-except for graceful error handling

- [ ] 11. Final integration and testing
  - [ ]* 11.1 Write end-to-end integration test
    - Test complete flow: load → preprocess → train → predict → recommend
    - Verify accuracy meets 90%+ threshold on actual Kaggle dataset
    - Test with sample symptom inputs
    - _Requirements: 3.5_
  
  - [x] 11.2 Add code comments and documentation
    - Add docstrings to all functions
    - Add inline comments explaining key steps
    - Add comment referencing Hassan & Elagamy paper and 97.75% accuracy
    - Verify code is under 250 lines
    - _Requirements: 8.2, 8.3_

- [x] 12. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property tests validate universal correctness across diverse inputs
- Unit tests validate specific examples and edge cases
- The single-file constraint keeps implementation simple and beginner-friendly
- GUI mode is optional and can be enabled via USE_GUI flag
- All randomization uses random_state=42 for reproducibility
