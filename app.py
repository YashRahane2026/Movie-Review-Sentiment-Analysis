import streamlit as st
import pickle
import re

# load model & vectorizer
model = pickle.load(open("naive_bayes_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# preprocessing (simple)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

# UI
st.title("🎬 Movie Review Sentiment Analysis")

review = st.text_area("Enter Movie Review:")

if st.button("Predict"):
    
    if review.strip() == "":
        st.warning("Please enter a review")
    
    else:
        cleaned = clean_text(review)
        review_vector = vectorizer.transform([cleaned])
        
        prediction = model.predict(review_vector)[0]
        if prediction == "positive":
            st.success("✅ Positive Review 😊")
        else:
            st.error("❌ Negative Review 😞")