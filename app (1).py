
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load model
saved = joblib.load("student_model.pkl")

model = saved["model"]
features = saved["features"]

# Website heading
st.title("🎓 Student Performance Prediction System")

st.subheader("AI / ML Based Academic Performance Prediction")

st.write(
    "Enter student academic details to predict their performance."
)

st.divider()

# Student details
st.header("📚 Student Details")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.number_input(
        "Daily Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=8.0,
        step=0.5
    )

    attendance = st.slider(
        "Attendance Percentage",
        min_value=0,
        max_value=100,
        value=90
    )

with col2:
    previous_marks = st.slider(
        "Previous Exam Marks",
        min_value=0,
        max_value=100,
        value=80
    )

    assignment_score = st.slider(
        "Assignment Score",
        min_value=0,
        max_value=100,
        value=85
    )

st.divider()

# Prediction
if st.button("🔍 Predict Performance", use_container_width=True):

    input_data = pd.DataFrame(
        [[
            study_hours,
            attendance,
            previous_marks,
            assignment_score
        ]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.subheader("📊 Prediction Result")

    if prediction == "Good":
        st.success("🌟 Good Performance")

    elif prediction == "Average":
        st.warning("📘 Average Performance")

    else:
        st.error("⚠️ Poor Performance")

    st.subheader("Student Input Details")

    st.dataframe(
        input_data,
        use_container_width=True
    )

    # Probability chart
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        result_df = pd.DataFrame({
            "Performance": model.classes_,
            "Probability (%)": probabilities * 100
        })

        st.subheader("Prediction Probability")

        st.bar_chart(
            result_df.set_index("Performance")
        )

st.divider()

st.caption(
    "Educational project demonstration. "
    "Model is trained using a small sample dataset."
)
