# Design Document: Simple Disease Predictor

## Overview

The Simple Disease Predictor is a single-file Python application that demonstrates supervised machine learning for medical diagnosis. The system follows a pipeline architecture: data loading → preprocessing → model training → prediction → recommendation display. 

The design is inspired by Hassan & Elagamy's 2025 research paper which achieved 97.75% accuracy using SVC. Our simplified implementation targets 90%+ accuracy while maintaining code clarity for educational purposes. The system uses scikit-learn's Support Vector Classifier with RBF kernel, SMOTE for class balancing, and StandardScaler for feature normalization.

Key design principles:
- Single-file implementation for simplicity
- Minimal dependencies (no deep learning frameworks)
- Reproducible results (random_state=42 throughout)
- Dual interface support (console + optional GUI)

## Architecture

The system follows a linear pipeline architecture with five main stages:

```
[Data Loading] → [Preprocessing] → [Model Training] → [Prediction] → [Recommendation]
```

**Stage 1: Data Loading**
- Reads two CSV files using pandas
- Validates data integrity (41 diseases expected)
- Stores datasets in memory for the session

**Stage 2: Preprocessing**
- Feature-target separation
- StandardScaler normalization (fit on training data)
- SMOTE oversampling for class balance
- Train-test split (80/20)

**Stage 3: Model Training**
- SVC with RBF kernel training
- Model evaluation on test set
- Performance metrics display

**Stage 4: Prediction**
- User symptom input parsing
- Feature vector construction
- Scaling transformation
- SVC prediction with probability

**Stage 5: Recommendation**
- Disease-to-precaution lookup
- Precaution formatting and display

**Interface Layer:**
- Console mode: Simple text-based loop
- GUI mode (optional): Tkinter window with entry field and result display

## Components and Interfaces

### Component 1: DataLoader

**Responsibility:** Load and validate CSV datasets

**Interface:**
```python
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
```

**Implementation Notes:**
- Uses pandas.read_csv()
- Prints dataset shape and unique disease count
- Validates 41 unique diseases in prognosis column

### Component 2: DataPreprocessor

**Responsibility:** Transform raw data into ML-ready format

**Interface:**
```python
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
```

**Implementation Notes:**
- Separates X (all columns except 'prognosis') from y ('prognosis')
- Fits StandardScaler on X_train only, transforms both train and test
- Applies SMOTE after train-test split to avoid data leakage
- Uses random_state=42 for reproducibility

### Component 3: ModelTrainer

**Responsibility:** Train and evaluate SVC model

**Interface:**
```python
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
```

**Implementation Notes:**
- Creates SVC(kernel='rbf', probability=True, random_state=42)
- Fits on training data
- Evaluates on test set using accuracy_score and classification_report
- Prints metrics to console

### Component 4: DiseasePredictor

**Responsibility:** Predict disease from symptom list

**Interface:**
```python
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
```

**Implementation Notes:**
- Creates zero vector of length = len(feature_names)
- Sets vector[i] = 1 where feature_names[i] in symptoms_list (case-insensitive)
- Ignores unrecognized symptoms silently
- Applies scaler.transform()
- Uses model.predict() for disease and model.predict_proba() for confidence
- Returns max probability as confidence

### Component 5: RecommendationEngine

**Responsibility:** Retrieve precautions for predicted disease

**Interface:**
```python
def get_precautions(disease_name, precautions_df):
    """
    Get precautionary recommendations for a disease.
    
    Args:
        disease_name: String name of disease
        precautions_df: DataFrame with disease precautions
    
    Returns:
        list: Four precaution strings (or "N/A" for missing values)
    """
```

**Implementation Notes:**
- Looks up disease in precautions_df['Disease'] column
- Extracts 4 precaution columns (typically named Precaution_1 through Precaution_4)
- Replaces NaN/None with "N/A"
- Returns as list of strings

### Component 6: ConsoleInterface

**Responsibility:** Provide text-based user interaction

**Interface:**
```python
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
```

**Implementation Notes:**
- Infinite loop with exit condition
- Prompts: "Enter symptoms (comma-separated) or 'exit': "
- Parses input by splitting on commas and stripping whitespace
- Calls predict_disease() and get_precautions()
- Formats output: disease, confidence %, precautions list

### Component 7: GUIInterface (Optional)

**Responsibility:** Provide graphical user interaction

**Interface:**
```python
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
```

**Implementation Notes:**
- Creates Tkinter root window (title: "Simple Disease Predictor")
- Components:
  - Label: "Enter symptoms (comma-separated):"
  - Entry widget for symptom input
  - Button: "Predict" (calls prediction handler)
  - Text widget: Displays results (disease, confidence, precautions)
  - Label: "Demo only – not real medical advice" (disclaimer)
- Prediction handler:
  - Gets text from Entry widget
  - Calls predict_disease() and get_precautions()
  - Formats and displays in Text widget

## Data Models

### Symptom Dataset (dataset.csv)

**Structure:**
```
Columns: [symptom_1, symptom_2, ..., symptom_N, prognosis]
Rows: ~4920 samples (varies by dataset version)
```

**Schema:**
- symptom_1 to symptom_N: Binary or categorical symptom indicators
- prognosis: String disease name (41 unique values)

**Example:**
```
itching, skin_rash, nodal_skin_eruptions, ..., prognosis
1,       1,         0,                    ..., Fungal infection
```

### Precaution Dataset (symptom_precaution.csv)

**Structure:**
```
Columns: [Disease, Precaution_1, Precaution_2, Precaution_3, Precaution_4]
Rows: 41 (one per disease)
```

**Schema:**
- Disease: String disease name (matches prognosis values)
- Precaution_1 to Precaution_4: String recommendations

**Example:**
```
Disease,            Precaution_1,        Precaution_2,           ...
Fungal infection,   bath twice,          use detol or neem,      ...
```

### Feature Vector (Internal)

**Structure:**
```python
numpy.ndarray of shape (1, n_symptoms)
```

**Schema:**
- Each element is 0 or 1
- Index i corresponds to feature_names[i]
- 1 indicates symptom present, 0 indicates absent

**Example:**
```python
# If feature_names = ['itching', 'skin_rash', 'fatigue', ...]
# And user enters ['itching', 'fatigue']
# Vector = [1, 0, 1, 0, 0, ...]
```

### Prediction Output

**Structure:**
```python
tuple: (disease_name: str, confidence: float)
```

**Schema:**
- disease_name: One of 41 disease strings
- confidence: Float between 0.0 and 100.0

**Example:**
```python
('Fungal infection', 87.3)
```

### Precaution Output

**Structure:**
```python
list: [precaution_1: str, precaution_2: str, precaution_3: str, precaution_4: str]
```

**Schema:**
- Each element is a string recommendation or "N/A"

**Example:**
```python
['bath twice', 'use detol or neem', 'keep infected area dry', 'use clean cloths']
```

## Data Flow

**Training Flow:**
```
CSV Files → DataLoader → DataFrame
DataFrame → DataPreprocessor → (X_train, X_test, y_train, y_test, scaler)
Training Data → ModelTrainer → Trained SVC Model
```

**Prediction Flow:**
```
User Input (symptoms) → Parse to List
Symptom List → DiseasePredictor → Feature Vector
Feature Vector → Scaler → Scaled Vector
Scaled Vector → SVC Model → (Disease, Confidence)
Disease → RecommendationEngine → Precautions List
(Disease, Confidence, Precautions) → Interface → Display
```


## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Property 1: Feature-Target Separation

*For any* valid disease-symptom dataset, after preprocessing separates features from target, the feature matrix X should not contain the 'prognosis' column and the target vector y should contain only values from the 'prognosis' column.

**Validates: Requirements 2.1**

### Property 2: StandardScaler Normalization

*For any* feature matrix after StandardScaler transformation, each feature column should have a mean approximately equal to 0 (within tolerance ±0.1) and standard deviation approximately equal to 1 (within tolerance ±0.1).

**Validates: Requirements 2.2**

### Property 3: SMOTE Class Balancing

*For any* imbalanced dataset, after applying SMOTE, the ratio between the largest and smallest class counts should be smaller than before SMOTE was applied.

**Validates: Requirements 2.3**

### Property 4: Feature Vector Construction

*For any* list of symptom names and feature name list, the constructed feature vector should have exactly len(feature_names) elements, with value 1 at index i if feature_names[i] is in the symptom list (case-insensitive), and 0 otherwise.

**Validates: Requirements 4.1**

### Property 5: Prediction Output Validity

*For any* valid feature vector input, the prediction should return a disease name that exists in the set of 41 known diseases, and a confidence value between 0.0 and 100.0 that equals the maximum probability from the model multiplied by 100.

**Validates: Requirements 4.3, 4.4**

### Property 6: Invalid Symptom Handling

*For any* symptom list containing both valid and invalid symptom names, the prediction function should process successfully without raising an error, using only the valid symptoms to construct the feature vector.

**Validates: Requirements 4.5**

### Property 7: Precaution Output Format

*For any* disease name that exists in the precautions dataset, the get_precautions function should return a list containing exactly 4 string elements.

**Validates: Requirements 5.1, 5.2, 5.4**

### Property 8: Missing Precaution Handling

*For any* disease with missing precaution values (NaN or None), the returned precaution list should contain the string "N/A" in place of each missing value.

**Validates: Requirements 5.3**

## Error Handling

### File Loading Errors

**Error Type:** FileNotFoundError

**Trigger:** Missing dataset.csv or symptom_precaution.csv

**Handling:**
- Catch exception during file loading
- Display clear error message: "Error: [filename] not found. Please ensure dataset files are in the same folder."
- Exit gracefully with non-zero exit code

### Data Validation Errors

**Error Type:** ValueError

**Trigger:** Dataset doesn't contain expected 41 diseases

**Handling:**
- Check unique disease count after loading
- Display warning: "Warning: Expected 41 diseases, found [count]"
- Continue execution (allow for dataset variations)

### Empty Symptom Input

**Error Type:** None (graceful handling)

**Trigger:** User enters empty string or only whitespace

**Handling:**
- Check if symptom list is empty after parsing
- Display message: "Please enter at least one symptom"
- Continue loop (console mode) or clear result (GUI mode)

### All Invalid Symptoms

**Error Type:** None (graceful handling)

**Trigger:** User enters only unrecognized symptoms

**Handling:**
- Feature vector will be all zeros
- Model will still make prediction (may have low confidence)
- Display result normally with warning: "Note: Some symptoms were not recognized"

### Missing Precautions

**Error Type:** None (graceful handling)

**Trigger:** Disease not found in precautions dataset

**Handling:**
- Return list of four "N/A" strings
- Display normally (user sees "N/A" for all precautions)

### Model Training Failure

**Error Type:** Exception from scikit-learn

**Trigger:** Insufficient data or memory issues

**Handling:**
- Catch exception during model.fit()
- Display error: "Error: Model training failed - [exception message]"
- Exit gracefully

## Testing Strategy

### Dual Testing Approach

The system requires both unit testing and property-based testing for comprehensive coverage:

- **Unit tests**: Verify specific examples, edge cases, and error conditions
- **Property tests**: Verify universal properties across all inputs

Both approaches are complementary and necessary. Unit tests catch concrete bugs in specific scenarios, while property tests verify general correctness across a wide range of inputs.

### Unit Testing

Unit tests should focus on:

1. **Specific Examples:**
   - Loading valid CSV files successfully
   - Training model with sample data
   - Predicting disease for known symptom combinations
   - Retrieving precautions for specific diseases

2. **Edge Cases:**
   - Empty symptom input
   - Single symptom input
   - All symptoms present
   - Disease not in precautions dataset

3. **Error Conditions:**
   - Missing dataset files
   - Malformed CSV data
   - Invalid file paths

4. **Integration Points:**
   - End-to-end flow: load → preprocess → train → predict → recommend
   - Console mode loop behavior
   - GUI mode initialization (if enabled)

### Property-Based Testing

Property tests should be implemented using a property-based testing library for Python (e.g., Hypothesis). Each test must:

- Run a minimum of 100 iterations
- Reference the corresponding design property
- Use the tag format: **Feature: simple-disease-predictor, Property {number}: {property_text}**

**Property Test Specifications:**

1. **Property 1 Test (Feature-Target Separation)**
   - Generate random DataFrames with 'prognosis' column
   - Verify X doesn't contain 'prognosis', y contains only 'prognosis' values
   - Tag: *Feature: simple-disease-predictor, Property 1: Feature-target separation*

2. **Property 2 Test (StandardScaler Normalization)**
   - Generate random feature matrices
   - Apply StandardScaler
   - Verify mean ≈ 0 and std ≈ 1 for each column
   - Tag: *Feature: simple-disease-predictor, Property 2: StandardScaler normalization*

3. **Property 3 Test (SMOTE Balancing)**
   - Generate imbalanced datasets with varying class distributions
   - Apply SMOTE
   - Verify class distribution is more balanced (max/min ratio decreased)
   - Tag: *Feature: simple-disease-predictor, Property 3: SMOTE class balancing*

4. **Property 4 Test (Feature Vector Construction)**
   - Generate random symptom lists and feature name lists
   - Construct feature vectors
   - Verify correct length and 1/0 placement
   - Tag: *Feature: simple-disease-predictor, Property 4: Feature vector construction*

5. **Property 5 Test (Prediction Output Validity)**
   - Generate random valid feature vectors
   - Make predictions
   - Verify disease in known set and confidence in [0, 100]
   - Tag: *Feature: simple-disease-predictor, Property 5: Prediction output validity*

6. **Property 6 Test (Invalid Symptom Handling)**
   - Generate symptom lists with mix of valid and invalid names
   - Verify no exceptions raised
   - Verify prediction completes successfully
   - Tag: *Feature: simple-disease-predictor, Property 6: Invalid symptom handling*

7. **Property 7 Test (Precaution Output Format)**
   - Generate random disease names from precautions dataset
   - Retrieve precautions
   - Verify list length equals 4 and all elements are strings
   - Tag: *Feature: simple-disease-predictor, Property 7: Precaution output format*

8. **Property 8 Test (Missing Precaution Handling)**
   - Generate precaution DataFrames with random NaN values
   - Retrieve precautions
   - Verify "N/A" appears for missing values
   - Tag: *Feature: simple-disease-predictor, Property 8: Missing precaution handling*

### Test Configuration

- **Testing Framework:** pytest for unit tests, Hypothesis for property tests
- **Minimum Iterations:** 100 per property test
- **Random Seed:** Use random_state=42 for reproducible test data generation
- **Coverage Target:** 90%+ code coverage
- **Test File:** tests/test_disease_predictor.py

### Testing Notes

- Property tests are particularly valuable for this project because they validate the ML pipeline's correctness across diverse inputs
- Unit tests should verify the 90%+ accuracy requirement on the actual Kaggle dataset
- GUI testing is optional and can be manual (automated GUI testing adds complexity)
- Focus property tests on the core prediction pipeline, not UI components
