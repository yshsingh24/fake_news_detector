# ==========================================
# Fake News Detector Web App
# ==========================================

# Import libraries
import streamlit as st
import torch

from transformers import (
    BartTokenizer,
    BartForSequenceClassification
)

# ------------------------------------------
# Device setup
# ------------------------------------------

device = torch.device("cpu")

# ------------------------------------------
# Load trained model
# ------------------------------------------

model = BartForSequenceClassification.from_pretrained(
    "facebook/bart-base",
    num_labels=2
)
# Move model to CPU
model.to(device)

# Evaluation mode
model.eval()

# ------------------------------------------
# Load tokenizer
# ------------------------------------------

tokenizer = BartTokenizer.from_pretrained(
    "facebook/bart-base"
)

# ------------------------------------------
# Streamlit page settings
# ------------------------------------------

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ------------------------------------------
# Title
# ------------------------------------------

st.title("📰 Fake News Detector")

st.write(
    "Detect whether a news article is REAL or FAKE using BART AI model."
)

# ------------------------------------------
# Text input
# ------------------------------------------

news_text = st.text_area(
    "Enter News Article:",
    height=250
)

# ------------------------------------------
# Prediction button
# ------------------------------------------

if st.button("Detect News"):

    if news_text.strip() == "":
        st.warning("Please enter some news text.")

    else:

        # Tokenize input
        inputs = tokenizer(
            news_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        # Move tensors to device
        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # Prediction
        with torch.no_grad():
            outputs = model(**inputs)

        # Get prediction
        prediction = torch.argmax(
            outputs.logits
        ).item()

        # Confidence score
        confidence = torch.softmax(
            outputs.logits,
            dim=1
        )

        confidence_score = confidence.max().item()

        # Display result
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("✅ REAL NEWS")

        else:
            st.error("❌ FAKE NEWS")

        st.write(
            f"Confidence Score: {confidence_score:.2f}"
        )