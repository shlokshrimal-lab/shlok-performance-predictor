
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# --- 1. Define load_model_and_scaler function and cache it ---
@st.cache_resource
def load_model_and_scaler():
    # Replicate synthetic student performance data generation logic
    n_samples = 1000
    np.random.seed(42) # for reproducibility

    study_hours = np.random.uniform(1, 10, n_samples)
    attendance = np.random.uniform(0.6, 1.0, n_samples)
    extra_activities = np.random.choice([0, 1], n_samples, p=[0.5, 0.5])
    parental_support = np.random.randint(1, 6, n_samples)
    previous_grade = np.random.uniform(50, 100, n_samples)

    performance_score = (study_hours * 5).astype(float) + (previous_grade * 0.5).astype(float)
    performance_score += attendance * 20
    performance_score += extra_activities * 5
    performance_score += parental_support * 3
    performance_score += np.random.normal(0, 10, n_samples)
    performance_score = np.clip(performance_score, 0, 100)
    performance_score = np.round(performance_score, 1)

    student_df = pd.DataFrame({
        'Study_Hours': study_hours,
        'Attendance': attendance,
        'Extra_Activities': extra_activities,
        'Parental_Support': parental_support,
        'Previous_Grade': previous_grade,
        'Performance_Score': performance_score
    })

    # Replicate data preprocessing and Linear Regression model training logic
    X = student_df.drop('Performance_Score', axis=1)
    y = student_df['Performance_Score']

    numerical_features = ['Study_Hours', 'Attendance', 'Extra_Activities', 'Parental_Support', 'Previous_Grade']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X[numerical_features])
    X_processed = pd.DataFrame(X_scaled, columns=numerical_features, index=X.index)
    training_columns = X_processed.columns.tolist() # Store columns for consistent ordering

    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, scaler, training_columns, numerical_features

# --- 2. Call the cached function to load model and scaler ---
model, scaler, training_columns, numerical_features_base = load_model_and_scaler()

# --- 3. Define the predict_student_performance function ---
def predict_student_performance(new_student_data, model, scaler, training_columns, numerical_features):
    """
    Predicts student performance scores for new student data using the trained model and pre-fitted scaler.

    Args:
        new_student_data (dict or list of dicts): A dictionary representing a single
            student or a list of dictionaries for multiple students.
            Each dictionary must contain the numerical features used for training.
        model: The trained regression model.
        scaler: The fitted StandardScaler object.
        training_columns (list): A list of column names in the order the model was trained on.
        numerical_features (list): List of original numerical feature names.

    Returns:
        numpy.ndarray: Predicted performance scores.
    """
    # 1. Convert input to DataFrame
    if isinstance(new_student_data, dict):
        new_data_df = pd.DataFrame([new_student_data])
    elif isinstance(new_student_data, list):
        new_data_df = pd.DataFrame(new_student_data)
    else:
        raise ValueError("Input must be a dictionary or a list of dictionaries.")

    # 2. Validate that all required numerical features are present in the new data
    if not all(f in new_data_df.columns for f in numerical_features):
        missing = [f for f in numerical_features if f not in new_data_df.columns]
        raise ValueError(f"Missing required features in input data: {missing}")

    # 3. Use the provided scaler to transform the numerical features of the new data
    X_scaled_new = scaler.transform(new_data_df[numerical_features])

    # 4. Create a new DataFrame from the scaled numerical features
    X_processed_new = pd.DataFrame(X_scaled_new, columns=numerical_features, index=new_data_df.index)

    # 5. Ensure the order of columns matches training_columns (which are numerical_features here)
    X_processed_new = X_processed_new[training_columns] # Reorder to match training columns

    # 6. Use the model to predict the 'Performance_Score'
    predictions = model.predict(X_processed_new)

    return predictions

# --- 4. Streamlit UI ---
st.set_page_config(page_title="Student Performance Predictor", layout="centered")

st.title("📚 Student Performance Predictor")
st.write("Adjust the student characteristics below to predict their performance score.")

st.sidebar.header("Student Characteristics")

# Input widgets
study_hours = st.sidebar.slider("Study Hours (per week)", 1.0, 10.0, 5.0, step=0.5)
attendance = st.sidebar.slider("Attendance (%) ", 60, 100, 85)
# Convert attendance to a decimal for consistency with the model
attendance_decimal = attendance / 100.0
extra_activities = st.sidebar.selectbox("Engages in Extra Activities?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
parental_support = st.sidebar.slider("Parental Support (1=Low, 5=High)", 1, 5, 3)
previous_grade = st.sidebar.slider("Previous Grade (%)", 50, 100, 75)

# Create a dictionary for the new student data
new_student_input = {
    'Study_Hours': study_hours,
    'Attendance': attendance_decimal,
    'Extra_Activities': extra_activities,
    'Parental_Support': parental_support,
    'Previous_Grade': previous_grade
}

st.subheader("Prediction Results")

if st.button("Predict Performance"):
    predicted_score = predict_student_performance(
        new_student_input,
        model,
        scaler,
        training_columns,
        numerical_features_base
    )

    st.success(f"**Estimated Performance Score:** {predicted_score[0]:.2f} %")

    st.markdown("--- ")
    st.write("**Input Data for Prediction:**")
    st.json(new_student_input)
