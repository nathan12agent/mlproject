# Requirements Document

## Introduction

The Simple Disease Predictor is a beginner-friendly Python application that demonstrates machine learning concepts for medical diagnosis. Inspired by the research paper "Personalized medical recommendation system with machine learning" by Basma M. Hassan and Shahd Mohamed Elagamy (2025), this project uses a Support Vector Classifier (SVC) to predict diseases from symptoms and provide basic precautionary recommendations. The system is designed as an educational tool to showcase ML concepts with minimal complexity while achieving practical accuracy (~90%+).

## Glossary

- **System**: The Simple Disease Predictor application
- **SVC**: Support Vector Classifier, the machine learning model used for prediction
- **SMOTE**: Synthetic Minority Over-sampling Technique for balancing class distribution
- **Symptom**: A medical condition or sign reported by the user (e.g., itching, fever)
- **Prognosis**: The predicted disease based on input symptoms
- **Precaution**: A recommended preventive measure for a specific disease
- **Confidence**: The probability score (0-100%) indicating prediction certainty
- **Dataset**: The Kaggle disease-symptom CSV files used for training

## Requirements

### Requirement 1: Data Loading and Validation

**User Story:** As a developer, I want to load and validate the required CSV datasets, so that the system has the necessary data for training and recommendations.

#### Acceptance Criteria

1. WHEN the System starts, THE System SHALL load the dataset.csv file containing symptoms and prognosis data
2. WHEN the System starts, THE System SHALL load the symptom_precaution.csv file containing disease precautions
3. WHEN dataset files are loaded, THE System SHALL validate that dataset.csv contains exactly 41 unique diseases
4. WHEN dataset files are loaded, THE System SHALL display the shape of the loaded data
5. IF a required dataset file is missing, THEN THE System SHALL display an error message indicating which file is missing

### Requirement 2: Data Preprocessing

**User Story:** As a developer, I want to preprocess the training data properly, so that the model can learn effectively from balanced and normalized data.

#### Acceptance Criteria

1. WHEN preprocessing data, THE System SHALL separate features (symptoms) from the target variable (prognosis)
2. WHEN preprocessing data, THE System SHALL apply StandardScaler to normalize all feature values
3. WHEN preprocessing data, THE System SHALL apply SMOTE to balance class distribution across all diseases
4. WHEN splitting data, THE System SHALL use an 80/20 train-test split with random_state=42
5. THE System SHALL use random_state=42 for all operations requiring randomization

### Requirement 3: Model Training

**User Story:** As a developer, I want to train a Support Vector Classifier model, so that the system can predict diseases from symptom patterns.

#### Acceptance Criteria

1. THE System SHALL train an SVC model with RBF kernel and probability estimation enabled
2. WHEN training completes, THE System SHALL evaluate the model on the test set
3. WHEN training completes, THE System SHALL display the accuracy score on the test set
4. WHEN training completes, THE System SHALL display a classification report showing precision, recall, and F1-score
5. THE System SHALL achieve a minimum accuracy of 90% on the test set

### Requirement 4: Disease Prediction

**User Story:** As a user, I want to input symptoms and receive a disease prediction with confidence level, so that I can understand potential health conditions.

#### Acceptance Criteria

1. WHEN a user provides a list of symptom names, THE System SHALL create a feature vector with 1s for present symptoms and 0s for absent symptoms
2. WHEN predicting, THE System SHALL apply the same scaling transformation used during training
3. WHEN predicting, THE System SHALL return the predicted disease name
4. WHEN predicting, THE System SHALL return a confidence percentage based on the maximum probability
5. WHEN a user enters an unrecognized symptom, THE System SHALL ignore it silently and continue with valid symptoms

### Requirement 5: Precaution Recommendations

**User Story:** As a user, I want to receive precautionary recommendations for the predicted disease, so that I can take appropriate preventive measures.

#### Acceptance Criteria

1. WHEN a disease is predicted, THE System SHALL look up the disease in the precautions dataset
2. WHEN precautions are found, THE System SHALL return all four precaution columns for the disease
3. WHEN a precaution value is missing, THE System SHALL display "N/A" for that precaution
4. THE System SHALL return precautions as a list of strings

### Requirement 6: Console Interface

**User Story:** As a user, I want to interact with the system through a simple console interface, so that I can quickly test predictions without a GUI.

#### Acceptance Criteria

1. WHEN the console mode starts, THE System SHALL prompt the user to enter symptoms as comma-separated values
2. WHEN the user enters symptoms, THE System SHALL display the predicted disease name
3. WHEN the user enters symptoms, THE System SHALL display the confidence percentage
4. WHEN the user enters symptoms, THE System SHALL display the list of precautions
5. WHEN the user types 'exit', THE System SHALL terminate the console session
6. WHILE in console mode, THE System SHALL continue accepting new symptom inputs until exit is requested

### Requirement 7: Optional GUI Interface

**User Story:** As a user, I want an optional graphical interface, so that I can interact with the system in a more user-friendly way.

#### Acceptance Criteria

1. WHERE the GUI mode is enabled, THE System SHALL display a Tkinter window with symptom input field
2. WHERE the GUI mode is enabled, THE System SHALL provide a "Predict" button to trigger prediction
3. WHEN the Predict button is clicked, THE System SHALL display the disease name, confidence, and precautions in a text box
4. WHERE the GUI mode is enabled, THE System SHALL display a disclaimer stating "Demo only – not real medical advice"
5. THE System SHALL allow toggling between console and GUI mode via a configuration flag

### Requirement 8: Code Organization and Documentation

**User Story:** As a developer, I want well-organized and documented code, so that the implementation is easy to understand and maintain.

#### Acceptance Criteria

1. THE System SHALL be implemented in a single Python file named disease_predictor_simple.py
2. THE System SHALL include comments explaining connections to the research paper
3. THE System SHALL keep the total code under 250 lines
4. THE System SHALL import only the specified libraries: pandas, numpy, sklearn components, imblearn.SMOTE, tkinter, and warnings
5. THE System SHALL include clear function definitions for prediction and recommendation logic
