# ==========================================================
# FINAL SENTIMENT ANALYSIS (CONTINUAL LEARNING VERSION)
# ==========================================================

import os
import re
import shutil
import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt
from textblob import TextBlob

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# ─────────────────────────────
# CONFIG
# ─────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
MODEL_SAVE_DIR = "trained_sentiment_model"
DATA_FILE = "test.csv"

FEEDBACK_FILE = os.path.join(MODEL_SAVE_DIR, "user_feedback.csv")
RETRAIN_THRESHOLD = 10

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="Sentiment Analyzer", layout="wide")

# SESSION STATE
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ─────────────────────────────
# TEXT PROCESSING
# ─────────────────────────────
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()

def correct_spelling(text):
    try:
        return str(TextBlob(text).correct())
    except:
        return text

# ─────────────────────────────
# LOAD DATA
# ─────────────────────────────
def load_data(file):
    df = pd.read_csv(file)

    if "text" not in df.columns or "sentiment" not in df.columns:
        st.error("Dataset must contain 'text' and 'sentiment'")
        st.stop()

    df = df[["text", "sentiment"]].copy()
    df["text"] = df["text"].apply(clean_text)
    df.dropna(inplace=True)

    return df

# ─────────────────────────────
# TRAIN MODEL (CONTINUAL LEARNING)
# ─────────────────────────────
def train_model(df):
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["sentiment"])

    X_train, X_val, y_train, y_val = train_test_split(
        df["text"], df["label"], test_size=0.2
    )

    # 🔥 CONTINUAL LEARNING FIX
    if os.path.exists(MODEL_SAVE_DIR):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_SAVE_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_SAVE_DIR)

        # safety check
        if model.config.num_labels != len(le.classes_):
            st.error("Label mismatch! Cannot continue training.")
            return
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(le.classes_)
        )

    model = model.to(DEVICE)

    train_enc = tokenizer(list(X_train), truncation=True, padding=True)
    val_enc = tokenizer(list(X_val), truncation=True, padding=True)

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

        def __len__(self):
            return len(self.labels)

    train_ds = Dataset(train_enc, list(y_train))
    val_ds = Dataset(val_enc, list(y_val))

    args = TrainingArguments(
        output_dir="temp_output",
        num_train_epochs=1,   # faster for retraining
        per_device_train_batch_size=4,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds
    )

    trainer.train()

    # SAFE SAVE (no crash)
    temp_dir = MODEL_SAVE_DIR + "_temp"
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    model.save_pretrained(temp_dir)
    tokenizer.save_pretrained(temp_dir)

    if os.path.exists(MODEL_SAVE_DIR):
        shutil.rmtree(MODEL_SAVE_DIR)

    os.rename(temp_dir, MODEL_SAVE_DIR)

    np.save(os.path.join(MODEL_SAVE_DIR, "labels.npy"), le.classes_)
    df.to_csv(os.path.join(MODEL_SAVE_DIR, "base_data.csv"), index=False)

# ─────────────────────────────
# LOAD MODEL
# ─────────────────────────────
@st.cache_resource
def load_model(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE)

    label_path = os.path.join(path, "labels.npy")

    if os.path.exists(label_path):
        labels = np.load(label_path, allow_pickle=True)
    else:
        labels = np.array(["negative", "neutral", "positive"])
        np.save(label_path, labels)

    return tokenizer, model, labels

# ─────────────────────────────
# PREDICT
# ─────────────────────────────
def predict(text, tokenizer, model, labels):
    text = clean_text(text)
    corrected = correct_spelling(text)

    inputs = tokenizer(corrected, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    idx = np.argmax(probs)

    if idx >= len(labels):
        return corrected, "UNKNOWN", probs, probs[idx]

    return corrected, labels[idx], probs, probs[idx]

# ─────────────────────────────
# RETRAIN
# ─────────────────────────────
def retrain_now():
    if not os.path.exists(FEEDBACK_FILE):
        st.warning("No feedback data")
        return

    df = pd.read_csv(FEEDBACK_FILE)

    base_path = os.path.join(MODEL_SAVE_DIR, "base_data.csv")

    if os.path.exists(base_path):
        base_df = pd.read_csv(base_path)
        df = pd.concat([base_df, df])

    train_model(df)

    st.cache_resource.clear()
    st.success("Model updated (not replaced)")

# ─────────────────────────────
# MAIN APP
# ─────────────────────────────
def main():
    st.title("🚀 Sentiment Analysis (Continual Learning AI)")

    tab1, tab2, tab3 = st.tabs(["Train", "Predict", "Feedback"])

    # TRAIN
    with tab1:
        if os.path.exists(DATA_FILE):
            df = load_data(DATA_FILE)
            if st.button("Train Model"):
                train_model(df)
                st.success("Training Done")
        else:
            st.warning("Add test.csv")

    # PREDICT
    with tab2:
        if os.path.exists(MODEL_SAVE_DIR):
            tokenizer, model, labels = load_model(MODEL_SAVE_DIR)

            text = st.text_area("Enter text")

            if st.button("Predict"):
                result = predict(text, tokenizer, model, labels)
                st.session_state.last_prediction = result

            if st.session_state.last_prediction:
                corrected, label, probs, conf = st.session_state.last_prediction

                st.write("Text:", corrected)
                st.metric("Sentiment", label)
                st.metric("Confidence", f"{conf:.2%}")

                # small graph
                col1, col2, col3 = st.columns([1,2,1])
                with col2:
                    fig, ax = plt.subplots(figsize=(4,3))
                    ax.bar(labels, probs)
                    st.pyplot(fig)

                st.subheader("Was this correct?")
                choice = st.radio("Select:", ["Yes", "No"])

                if choice == "Yes":
                    if st.button("Save"):
                        df = pd.DataFrame([[corrected, label]], columns=["text","sentiment"])
                        df.to_csv(FEEDBACK_FILE, mode='a', header=not os.path.exists(FEEDBACK_FILE), index=False)
                        st.success("Saved")

                if choice == "No":
                    new_label = st.selectbox("Correct label:", labels)
                    if st.button("Submit Correction"):
                        df = pd.DataFrame([[corrected, new_label]], columns=["text","sentiment"])
                        df.to_csv(FEEDBACK_FILE, mode='a', header=not os.path.exists(FEEDBACK_FILE), index=False)
                        st.success("Correction saved")

            if st.button("🔁 Retrain Model"):
                retrain_now()

        else:
            st.error("Train model first")

    # FEEDBACK
    with tab3:
        if os.path.exists(FEEDBACK_FILE):
            df = pd.read_csv(FEEDBACK_FILE)
            st.dataframe(df)

            if st.button("Delete Feedback"):
                os.remove(FEEDBACK_FILE)
                st.success("Deleted")
        else:
            st.info("No feedback yet")

# ─────────────────────────────
if __name__ == "__main__":
    main()