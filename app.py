import streamlit as st
import joblib
import re

# --- Load the Saved Model and Vectorizer ---
# Use a try-except block to handle potential file not found errors
try:
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
except FileNotFoundError:
    st.error("Model or vectorizer files not found. Please run the 'train_model.py' script first.")
    st.stop() # Stop the app if files are not found

# --- Define the Text Cleaning Function ---
# This must be the same function used during training
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = text.lower()
    return text

# --- Streamlit App Interface ---
st.set_page_config(page_title="Sentiment Analysis App", page_icon="😊", layout="centered")

# Custom CSS for styling
st.markdown("""
<style>
    .stApp {
        background-color: #f0f2f6;
    }
    .stTextArea textarea {
        border: 2px solid #4CAF50;
        border-radius: 10px;
        font-size: 16px;
    }
    .stButton button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        font-size: 18px;
        padding: 10px 24px;
    }
    .sentiment-positive {
        color: #2e7d32;
        font-size: 24px;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #d32f2f;
        font-size: 24px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review below, and the model will predict whether it's positive or negative.")

# --- User Input ---
user_input = st.text_area("Enter your review here:", height=150)

# --- Prediction Logic ---
if st.button("Analyze Sentiment"):
    if user_input:
        # 1. Clean the user's input
        cleaned_input = clean_text(user_input)

        # 2. Transform the input using the loaded vectorizer
        transformed_input = vectorizer.transform([cleaned_input])

        # 3. Predict using the loaded model
        prediction = model.predict(transformed_input)

        # 4. Display the result
        st.write("---")
        st.subheader("Prediction:")
        if prediction[0] == 1:
            st.markdown('<p class="sentiment-positive">👍 Positive</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="sentiment-negative">👎 Negative</p>', unsafe_allow_html=True)
    else:
        st.warning("Please enter a review to analyze.")

