import streamlit as st
import numpy as np
import re
import pickle
import nltk
import os

# Get the folder where app.py lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)

st.set_page_config(page_title="IMDB Sentiment Analyzer", page_icon="🎬", layout="centered")

st.markdown("""
<style>
    .title { font-size: 2.4rem; font-weight: 700; color: #f5c518; text-align: center; }
    .subtitle { font-size: 1rem; color: #aaaaaa; text-align: center; margin-bottom: 2rem; }
    .result-positive {
        background: linear-gradient(135deg, #1a4731, #0d6e3a);
        border-left: 5px solid #00c853;
        border-radius: 10px; padding: 1.5rem; text-align: center; margin-top: 1.5rem;
    }
    .result-negative {
        background: linear-gradient(135deg, #4a1010, #8b0000);
        border-left: 5px solid #ff1744;
        border-radius: 10px; padding: 1.5rem; text-align: center; margin-top: 1.5rem;
    }
    .result-label { font-size: 2rem; font-weight: 700; color: white; }
    .result-conf  { font-size: 1rem; color: #cccccc; margin-top: 0.4rem; }
    .info-box { background-color: #1c1f26; border-radius: 10px; padding: 1rem 1.5rem; margin-top: 1.5rem; font-size: 0.9rem; color: #aaaaaa; }
</style>
""", unsafe_allow_html=True)

MAX_LEN = 200

@st.cache_resource
def load_assets():
    model_path     = os.path.join(BASE_DIR, "lstm_imdb_model.h5")
    tokenizer_path = os.path.join(BASE_DIR, "tokenizer.pkl")
    model = load_model(model_path)
    with open(tokenizer_path, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = word_tokenize(text)
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

def predict(text, model, tokenizer):
    cleaned = clean_text(text)
    seq     = tokenizer.texts_to_sequences([cleaned])
    padded  = pad_sequences(seq, maxlen=MAX_LEN)
    score   = model.predict(padded, verbose=0)[0][0]
    label   = "Positive" if score > 0.5 else "Negative"
    conf    = score if score > 0.5 else 1 - score
    return label, float(conf), cleaned

st.markdown('<div class="title">🎬 IMDB Sentiment Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Powered by LSTM · Trained on 50K movie reviews</div>', unsafe_allow_html=True)

try:
    model, tokenizer = load_assets()

    review = st.text_area("Enter a movie review:", placeholder="e.g. This movie was absolutely fantastic!", height=160)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        analyze = st.button("Analyze", use_container_width=True, type="primary")

    if analyze:
        if not review.strip():
            st.warning("Please enter a review first.")
        else:
            with st.spinner("Analyzing..."):
                label, conf, cleaned = predict(review, model, tokenizer)
            emoji     = "😊" if label == "Positive" else "😞"
            css_class = "result-positive" if label == "Positive" else "result-negative"
            st.markdown(f'<div class="{css_class}"><div class="result-label">{emoji} {label}</div><div class="result-conf">Confidence: {conf*100:.1f}%</div></div>', unsafe_allow_html=True)
            with st.expander("See cleaned text"):
                st.write(cleaned)

    st.markdown("---")
    st.markdown("**Try an example:**")
    examples = [
        "This movie was absolutely fantastic! I loved every moment of it.",
        "Terrible film, complete waste of time. Very boring and predictable.",
        "The acting was okay but the story was really disappointing.",
    ]
    for ex in examples:
        if st.button(ex[:60] + "...", key=ex):
            label, conf, cleaned = predict(ex, model, tokenizer)
            emoji     = "😊" if label == "Positive" else "😞"
            css_class = "result-positive" if label == "Positive" else "result-negative"
            st.markdown(f'<div class="{css_class}"><div class="result-label">{emoji} {label}</div><div class="result-conf">Confidence: {conf*100:.1f}%</div></div>', unsafe_allow_html=True)

    # st.markdown('<div class="info-box"><b>Model Info</b><br>Architecture: Embedding → LSTM(64) → Dense(1, sigmoid)<br>Dataset: IMDB 50K Movie Reviews<br>Test Accuracy: ~88%</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.info("Make sure lstm_imdb_model.h5 and tokenizer.pkl are in the same folder as app.py")
