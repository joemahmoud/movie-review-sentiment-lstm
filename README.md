# 🎬 IMDB Movie Review Sentiment Analyzer

> **Built for learning and self-improvement — a hands-on NLP & Deep Learning practice project.**

A sentiment analysis web application that classifies IMDB movie reviews as **Positive** or **Negative** using a trained LSTM neural network, served through an interactive Streamlit interface.

---

## 📸 Demo

| Input | Result |
|-------|--------|
| *"This movie was absolutely fantastic!"* | 😊 **Positive** — 97.3% |
| *"Terrible film, complete waste of time."* | 😞 **Negative** — 94.1% |

---

## 🚀 Features

- Paste any movie review and get an instant sentiment prediction
- Confidence score displayed alongside the result
- Built-in example reviews to try immediately
- Text preprocessing pipeline (cleaning → tokenizing → lemmatizing)
- Clean, styled Streamlit UI with dark theme

---

## 🧠 Model Details

| Property | Value |
|----------|-------|
| Architecture | Embedding → LSTM(64) → Dense(sigmoid) |
| Dataset | IMDB 50K Movie Reviews |
| Test Accuracy | ~88% |
| Framework | TensorFlow / Keras |

---

## 🗂️ Project Structure

```
├── app.py                  # Streamlit web application
├── exe_project5.ipynb      # Model training notebook
├── lstm_imdb_model.h5      # Saved trained LSTM model
├── tokenizer.pkl           # Fitted tokenizer
└── README.md
```

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/imdb-sentiment-analyzer.git
cd imdb-sentiment-analyzer
```

### 2. Install dependencies
```bash
pip install streamlit tensorflow nltk numpy
```

### 3. Run the app
```bash
streamlit run app.py
```

> Make sure `lstm_imdb_model.h5` and `tokenizer.pkl` are in the same directory as `app.py`.

---

## 🔄 Text Preprocessing Pipeline

```
Raw Review
    ↓ Lowercase
    ↓ Remove URLs & HTML tags
    ↓ Remove special characters
    ↓ Tokenize (NLTK)
    ↓ Remove stopwords
    ↓ Lemmatize
    ↓ Pad sequences (maxlen=200)
    ↓ LSTM Prediction
```

---

## 📚 Tech Stack

- **Python** — Core language
- **TensorFlow / Keras** — LSTM model training & inference
- **NLTK** — Text preprocessing (tokenization, stopwords, lemmatization)
- **Streamlit** — Interactive web application
- **Pandas / NumPy** — Data handling

---

## 🎯 Purpose

This project was built entirely as a **personal learning and training exercise**.  
The goal was to practice:
- NLP preprocessing techniques
- Building and training LSTM models from scratch
- Saving and deploying ML models
- Creating end-to-end pipelines from raw data to a live web app

> 💡 *Learning by building — every line of code here is part of the journey.*

---

## 📄 License

This project is open for educational use. Feel free to explore, fork, and learn from it.
