
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Student Academic Risk Prediction",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>
.stApp {
    background-color: #f4f6ff;
    color: #172033;
}

h1 {
    color: #382a88;
}

h2, h3 {
    color: #4338a5;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e0e5f5;
    padding: 18px;
    border-radius: 15px;
    box-shadow: 0 3px 10px rgba(80,80,150,0.08);
}

div.stButton > button {
    background: linear-gradient(90deg, #6545e8, #4776ed);
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    font-weight: bold;
}

div.stButton > button:hover {
    color: white;
    border: 1px solid #6545e8;
}

section[data-testid="stSidebar"] {
    background-color: #eef0ff;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL AND DATASET
# ==========================================
@st.cache_resource
def load_model():
    saved = joblib.load("student_model.pkl")
    return saved["model"], saved["features"]

@st.cache_data
def load_dataset():
    return pd.read_csv("dataset.csv")

model, features = load_model()
df = load_dataset()

# Target column
target_candidates = [
    "Performance",
    "performance",
    "Result",
    "Grade",
    "Target"
]

target_column = None

for column in target_candidates:
    if column in df.columns:
        target_column = column
        break

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("🎓 Student Predictor")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home - Prediction",
        "📊 Data Overview",
        "📈 Model Performance",
        "🎯 Feature Analysis",
        "🧑‍🎓 Academic Risk Prediction",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Project Information")
st.sidebar.write("Machine Learning Classification")
st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write("Dataset: Educational Sample")
st.sidebar.markdown("---")
st.sidebar.caption("AI/ML Academic Project")

# ==========================================
# HOME PAGE
# ==========================================
if page == "🏠 Home - Prediction":

    st.title("🎓 Student Performance Predictor")

    st.subheader(
        "Predicting Student Outcomes with Machine Learning"
    )

    st.write(
        "Enter student academic details to predict "
        "their expected academic performance."
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("📊 Dataset Records", len(df))
    col2.metric("🤖 Model Type", "Random Forest")
    col3.metric("🧠 Input Features", len(features))

    st.markdown("---")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("## 📈 Feature Importance")

        if hasattr(model, "feature_importances_"):

            importance_df = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            })

            importance_df = importance_df.sort_values(
                "Importance",
                ascending=True
            )

            st.bar_chart(
                importance_df.set_index("Feature")
            )

        else:
            st.info("Feature importance is unavailable.")

    with right:
        st.markdown("## 📚 Student Details")

        with st.form("prediction_form"):

            study_hours = st.slider(
                "Daily Study Hours",
                0.0, 24.0, 8.0, 0.5
            )

            attendance = st.slider(
                "Attendance Percentage",
                0, 100, 90
            )

            previous_marks = st.slider(
                "Previous Exam Marks",
                0, 100, 80
            )

            assignment_score = st.slider(
                "Assignment Score",
                0, 100, 85
            )

            predict_button = st.form_submit_button(
                "🔍 Predict Performance",
                use_container_width=True
            )

        if predict_button:

            input_values = [
                study_hours,
                attendance,
                previous_marks,
                assignment_score
            ]

            input_data = pd.DataFrame(
                [input_values],
                columns=features
            )

            prediction = model.predict(input_data)[0]

            st.markdown("---")
            st.markdown("## 🎯 Prediction Result")

            if prediction == "Good":
                st.success("🌟 GOOD PERFORMANCE")

            elif prediction == "Average":
                st.warning("📘 AVERAGE PERFORMANCE")

            else:
                st.error("⚠️ POOR PERFORMANCE")

            st.markdown("### Student Input Details")
            st.dataframe(
                input_data,
                use_container_width=True
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                probability_df = pd.DataFrame({
                    "Performance": model.classes_,
                    "Probability (%)": probabilities * 100
                })

                st.markdown("### 📊 Prediction Probability")

                st.bar_chart(
                    probability_df.set_index("Performance")
                )

# ==========================================
# DATA OVERVIEW
# ==========================================
elif page == "📊 Data Overview":

    st.title("📊 Student Dataset Overview")

    st.write(
        "Explore the dataset used for student performance prediction."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("---")

    st.markdown("## 📋 Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.markdown("## 📌 Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.markdown("## 🧹 Missing Values")

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )

    if target_column:

        st.markdown("## 🎓 Performance Distribution")

        distribution = df[target_column].value_counts()

        st.bar_chart(distribution)

# ==========================================
# MODEL PERFORMANCE
# ==========================================
elif page == "📈 Model Performance":

    st.title("📈 Model Performance Analysis")

    st.write(
        "Evaluation of the trained Random Forest model "
        "using a reproducible test split."
    )

    if target_column is None:

        st.warning(
            "Target column not found in dataset."
        )

    else:

        X = df[features]
        y = df[target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Test Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        col2.metric(
            "Test Records",
            len(X_test)
        )

        col3.metric(
            "Model",
            "Random Forest"
        )

        st.markdown("---")

        st.markdown("## 📋 Classification Report")

        report = classification_report(
            y_test,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df,
            use_container_width=True
        )

        st.markdown("## 🔥 Confusion Matrix")

        labels = model.classes_

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        )

        cm_df = pd.DataFrame(
            cm,
            index=labels,
            columns=labels
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        st.caption(
            "This evaluation uses a small sample dataset. "
            "Accuracy may not represent real-world performance."
        )

# ==========================================
# FEATURE ANALYSIS
# ==========================================
elif page == "🎯 Feature Analysis":

    st.title("🎯 Feature Analysis")

    st.write(
        "Analyze how academic features contribute "
        "to student performance."
    )

    if hasattr(model, "feature_importances_"):

        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        )

        st.markdown("## 🏆 Feature Importance Ranking")

        st.dataframe(
            importance_df,
            use_container_width=True
        )

        st.markdown("## 📊 Feature Importance Chart")

        st.bar_chart(
            importance_df.set_index("Feature")
        )

    st.markdown("---")

    st.markdown("## 📚 Feature Statistics")

    numeric_features = df[features].select_dtypes(
        include=np.number
    )

    st.dataframe(
        numeric_features.describe(),
        use_container_width=True
    )

    st.markdown("## 🔗 Feature Correlation")

    st.dataframe(
        numeric_features.corr(),
        use_container_width=True
    )

# ==========================================
# ACADEMIC RISK PREDICTION
# ==========================================
elif page == "🧑‍🎓 Academic Risk Prediction":

    st.title("🧑‍🎓 Student Academic Risk Prediction")

    st.write(
        "Estimate academic performance category "
        "based on student academic details."
    )

    st.markdown("---")

    with st.form("risk_form"):

        study_hours = st.slider(
            "Daily Study Hours",
            0.0, 24.0, 4.0, 0.5
        )

        attendance = st.slider(
            "Attendance Percentage",
            0, 100, 60
        )

        previous_marks = st.slider(
            "Previous Exam Marks",
            0, 100, 50
        )

        assignment_score = st.slider(
            "Assignment Score",
            0, 100, 50
        )

        risk_button = st.form_submit_button(
            "🚨 Analyze Academic Risk",
            use_container_width=True
        )

    if risk_button:

        input_values = [
            study_hours,
            attendance,
            previous_marks,
            assignment_score
        ]

        input_data = pd.DataFrame(
            [input_values],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        st.markdown("---")

        st.markdown("## 🎯 Academic Risk Result")

        if prediction == "Poor":

            st.error(
                "🔴 HIGH ACADEMIC RISK — Poor Performance"
            )

            st.write(
                "Suggested support: Regular study schedule, "
                "additional tutoring, and attendance improvement."
            )

        elif prediction == "Average":

            st.warning(
                "🟠 MODERATE ACADEMIC RISK — Average Performance"
            )

            st.write(
                "Suggested support: Improve study hours, "
                "assignment completion, and exam preparation."
            )

        else:

            st.success(
                "🟢 LOW ACADEMIC RISK — Good Performance"
            )

            st.write(
                "Suggested support: Maintain current "
                "study habits and academic progress."
            )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                input_data
            )[0]

            probability_df = pd.DataFrame({
                "Performance": model.classes_,
                "Probability (%)": probabilities * 100
            })

            st.markdown("## 📊 Risk Probability")

            st.bar_chart(
                probability_df.set_index("Performance")
            )

# ==========================================
# ABOUT PAGE
# ==========================================
elif page == "ℹ️ About":

    st.title("ℹ️ About the Project")

    st.markdown("""
    ## 🎓 Student Performance Prediction System

    This is an educational Artificial Intelligence
    and Machine Learning project.

    ### Technologies Used
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit

    ### Machine Learning Algorithm
    Random Forest Classifier

    ### Project Pipeline
    1. Data Collection
    2. Data Preprocessing
    3. Feature Selection
    4. Model Training
    5. Model Evaluation
    6. Prediction
    7. Streamlit Deployment

    ### Project Impact
    This demonstration explores how academic data
    can be used to identify student performance patterns.

    **Disclaimer:** The dataset is small and synthetic.
    Predictions are educational estimates and should
    not be used for real student decisions.
    """)

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")

st.caption(
    "🎓 Student Performance Prediction System | "
    "AI/ML Educational Demonstration"
)
