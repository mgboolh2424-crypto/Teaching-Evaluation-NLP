import streamlit as st
import pandas as pd
import joblib
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

stops = set(stopwords.words('english'))
stops -= {'not', 'no', 'never'}

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

model = joblib.load('best_model.joblib')
vectorizer = joblib.load('tfidf_vectorizer.joblib')

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = word_tokenize(text)
    words = [w for w in words if w not in stops]
    words = [stemmer.stem(w) for w in words]
    words = [lemmatizer.lemmatize(w) for w in words]

    return ' '.join(words)

st.title("Customer Review Sentiment Analysis")

st.write("Analyze customer reviews using NLP and Machine Learning.")

st.header("Individual Review Analysis")

review = st.text_area("Enter Your Review")

if st.button("Analyze Review"):
    if review.strip():
        processed = preprocess_text(review)
        features = vectorizer.transform([processed])
        prediction = model.predict(features)[0]

        st.subheader("Prediction")

        if prediction == "Positive":
            st.success("Positive Sentiment")
        elif prediction == "Negative":
            st.error("Negative Sentiment")
        else:
            st.info("Neutral Sentiment")
    else:
        st.warning("Please enter a review.")

st.divider()

st.header("Bulk Review Analysis")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(
            uploaded_file,
            sep=None,
            engine='python'
        )

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        text_column = st.selectbox(
            "Select Review Column",
            df.columns
        )

        if st.button("Analyze All Reviews"):

            processed = df[text_column].fillna("").apply(
                preprocess_text
            )

            features = vectorizer.transform(processed)

            df["Prediction"] = model.predict(features)

            st.subheader("Analysis Results")
            st.dataframe(df)

            counts = df["Prediction"].value_counts()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Reviews", len(df))
            col2.metric(
                "Positive",
                int(counts.get("Positive", 0))
            )
            col3.metric(
                "Negative",
                int(counts.get("Negative", 0))
            )
            col4.metric(
                "Neutral",
                int(counts.get("Neutral", 0))
            )

            st.subheader("Sentiment Distribution")
            st.bar_chart(counts)

            st.subheader("Sentiment Percentages")
            st.dataframe(
                (counts / len(df) * 100).round(2)
            )

            csv = df.to_csv(
                index=False
            ).encode('utf-8-sig')

            st.download_button(
                "Download Results",
                csv,
                "sentiment_results.csv",
                "text/csv"
            )

    except Exception as e:
        st.error(f"Error: {e}")
