
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("best_model.joblib")
vectorizer = joblib.load("tfidf_vectorizer 2.joblib")

st.title("Teaching Evaluation Sentiment Analysis")

review = st.text_area("Enter Review")

if st.button("Analyze"):

    review_vector = vectorizer.transform([review])

    prediction = model.predict(review_vector)

    st.write("Prediction:", prediction[0])

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.dataframe(df.head())
