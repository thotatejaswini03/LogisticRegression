#import libraries

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Page Config

st.set_page_config(
    page_title="Social Network Ads Prediction",
    layout="centered"
)

st.title("Social Network Ads Prediction")
st.write("Logistic Regression Classification Model")

# Load Dataset

@st.cache_data
def load_data():
    return pd.read_csv("Social_Network_Ads.csv")

df = load_data()

# Dataset Preview

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Remove unnecessary column if exists

if "User ID" in df.columns:
    df = df.drop("User ID", axis=1)

# Encoding

le = LabelEncoder()

df["Gender"] = le.fit_transform(df["Gender"])

# Features & Target

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model Training

model = LogisticRegression()

model.fit(X_train, y_train)

# Prediction

y_pred = model.predict(X_test)

# Evaluation

accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

# Visualization

st.subheader("Confusion Matrix")

fig, ax = plt.subplots()

ax.imshow(cm, cmap="Blues")

for i in range(len(cm)):
    for j in range(len(cm[0])):
        ax.text(j, i, cm[i, j],
                ha='center',
                va='center',
                color='black')

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# Metrics

st.subheader("Model Performance")

st.metric("Accuracy", f"{accuracy:.2%}")

st.text("Classification Report")

st.text(classification_report(y_test, y_pred))

# User Input

st.subheader("Predict Product Purchase")

gender = st.selectbox("Gender", ["Female", "Male"])

age = st.slider("Age", 18, 60, 30)

salary = st.slider(
    "Estimated Salary",
    10000,
    150000,
    50000
)

# Encode Input

gender_val = 1 if gender == "Male" else 0

# Final Input

input_data = np.array([[
    gender_val,
    age,
    salary
]])

# Scaling

input_scaled = scaler.transform(input_data)

# Prediction

prediction = model.predict(input_scaled)[0]

prediction_proba = model.predict_proba(input_scaled)[0][1]

# Output

if prediction == 1:
    st.success("Customer is likely to PURCHASE the product ✅")
else:
    st.error("Customer is NOT likely to purchase the product ❌")

st.info(f"Purchase Probability: {prediction_proba:.2%}")