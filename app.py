import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.title("📚 Multiple Linear Regression – Student Score Prediction")

# Load dataset
data = pd.read_csv("student_scores.csv")
st.subheader("📌 Dataset Preview")
st.dataframe(data)

# Train model
X = data[["StudyHours", "Attendance", "PreviousScore", "Extracurricular"]]
y = data["FinalScore"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

st.subheader("🎯 Enter Student Details")

study_hours = st.slider("Study Hours Per Day", 1, 12, 5)
attendance = st.slider("Attendance (%)", 40, 100, 75)
previous_score = st.slider("Previous Exam Score", 0, 100, 60)
extracurricular = st.selectbox("Participates in Extracurricular Activities?", [0, 1])

# Prediction
input_data = [[study_hours, attendance, previous_score, extracurricular]]
predicted_score = model.predict(input_data)[0]

st.subheader("📈 Predicted Final Score")
st.success(f"Estimated Score: **{predicted_score:.2f}** / 100")

# Optional: Model accuracy
score = model.score(X_test, y_test)
st.write(f"📊 Model Accuracy: **{score*100:.2f}%**")
