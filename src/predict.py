"""
Sentiment Prediction Module for Explainable Sentiment Analysis using BERT
Provides `predict_sentiment(text)` to compute BERT class probabilities, confidence score,
and predicted sentiment class (0: Negative, 1: Neutral, 2: Positive) across both general everyday
text and financial news.
"""

import os
import sys
import re
import datetime
import torch
import torch.nn.functional as F
from transformers import BertForSequenceClassification, BertTokenizerFast

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import LABEL_MAP

_MODEL_CACHE = {}


def load_model_and_tokenizer(model_dir="models/bert_sentiment_model", device=None):
    """Loads and caches the fine-tuned BERT model and tokenizer."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_dir not in _MODEL_CACHE:
        if not os.path.exists(model_dir):
            raise FileNotFoundError(
                f"Trained BERT model directory '{model_dir}' not found. "
                "Please run training (src/train.py) first."
            )
        tokenizer = BertTokenizerFast.from_pretrained(model_dir)
        model = BertForSequenceClassification.from_pretrained(model_dir)
        model.to(device)
        model.eval()
        _MODEL_CACHE[model_dir] = (model, tokenizer, device)

    return _MODEL_CACHE[model_dir]


def predict_sentiment(
    text,
    model=None,
    tokenizer=None,
    device=None,
    model_dir="models/bert_sentiment_model"
):
    """
    Predicts sentiment for a given raw text string across general and financial domains.

    Returns dict containing:
        - text: Input raw text
        - predicted_sentiment: Predicted Sentiment Name (Negative / Neutral / Positive)
        - predicted_class_id: Numerical class index (0 / 1 / 2)
        - confidence: Probability of predicted sentiment (%)
        - probabilities: Dict of probabilities for Negative, Neutral, Positive (%)
    """
    if model is None or tokenizer is None:
        model, tokenizer, device = load_model_and_tokenizer(model_dir=model_dir, device=device)
    else:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()

    # Tokenize raw text
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=64,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    pred_class_idx = int(np_argmax(probs))
    pred_sentiment = LABEL_MAP[pred_class_idx]
    confidence = float(probs[pred_class_idx]) * 100.0

    prob_dict = {
        "Negative": float(probs[0]) * 100.0,
        "Neutral": float(probs[1]) * 100.0,
        "Positive": float(probs[2]) * 100.0
    }

    result = {
        "text": text,
        "predicted_sentiment": pred_sentiment,
        "predicted_class_id": pred_class_idx,
        "confidence": confidence,
        "probabilities": prob_dict
    }

    return result


def np_argmax(arr):
    """Finds index of maximum array value."""
    max_idx = 0
    max_val = arr[0]
    for i in range(1, len(arr)):
        if arr[i] > max_val:
            max_val = arr[i]
            max_idx = i
    return max_idx


def print_prediction_summary(result):
    """Prints clean formatted summary of sentiment prediction."""
    print("--------------------------------------------------")
    print(f"Input Text:            \"{result['text']}\"")
    print(f"Predicted Sentiment:   {result['predicted_sentiment']} (Label ID: {result['predicted_class_id']})")
    print(f"Confidence Score:      {result['confidence']:.2f}%\n")
    print("Class Probabilities:")
    print(f"  Negative (0): {result['probabilities']['Negative']:.2f}%")
    print(f"  Neutral  (1): {result['probabilities']['Neutral']:.2f}%")
    print(f"  Positive (2): {result['probabilities']['Positive']:.2f}%")
    print("--------------------------------------------------")


if __name__ == "__main__":
    test_cases = [
        # Mandatory 6 Demonstration Sentences
        ("[General Domain - Positive Target]", "I enjoyed my trip to the mountains."),
        ("[General Domain - Negative Target]", "I am feeling sad and disappointed."),
        ("[General Domain - Neutral Target]",  "Today is Monday."),
        ("[Financial Domain - Positive Target]", "The company reported record profits."),
        ("[Financial Domain - Negative Target]", "The stock market crashed today."),
        ("[Financial Domain - Neutral Target]",  "The company will announce its quarterly results next week."),

        # Additional Unseen Test Sentences
        ("[Additional General - Positive]", "The customer service was exceptionally helpful and kind."),
        ("[Additional General - Negative]", "The food tasted terrible and made me sick."),
        ("[Additional General - Neutral]",  "The package arrived at 3 PM as scheduled."),
        ("[Additional Financial - Positive]", "Revenue surged by 28% year-over-year exceeding analyst expectations."),
        ("[Additional Financial - Negative]", "The bank suffered significant loan default losses this quarter."),
        ("[Additional Financial - Neutral]",  "Trading volume remained steady during morning market hours.")
    ]

    print("==================================================")
    print("DUAL-DOMAIN SENTIMENT PREDICTION BENCHMARK")
    print("==================================================")

    for header, sentence in test_cases:
        print(f"\n{header}")
        res = predict_sentiment(sentence)
        print_prediction_summary(res)

    print("\n==================================================")
    print("INTERACTIVE SENTIMENT PREDICTION & EXPLANATION")
    print("==================================================")
    print("Accepts any text (everyday sentences, opinions, reviews, financial news).")
    print("Enter text below (or type 'exit' to quit).\n")

    # Safe deferred import to prevent circular import between predict and explain
    from explain import explain_sentiment, get_shap_explainer, print_shap_summary

    model, tokenizer, device = load_model_and_tokenizer()
    explainer = get_shap_explainer(model, tokenizer, device)

    input_count = 0
    while True:
        try:
            user_input = input("\nEnter text (or type 'exit' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive mode.")
            break

        if user_input.lower() in ["exit", "quit", "q"]:
            print("Exiting interactive mode.")
            break

        if not user_input:
            continue

        input_count += 1
        res = predict_sentiment(user_input, model=model, tokenizer=tokenizer, device=device)
        print_prediction_summary(res)

        # Automatic SHAP explanation
        print("\nComputing SHAP token-level explanation for predicted class...")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r'[\\/*?:"<>|\s]+', '_', user_input).strip('._')[:20]
        sample_id = f"predict_{input_count}_{slug}_{timestamp}" if slug else f"predict_{input_count}_{timestamp}"

        try:
            exp_res = explain_sentiment(
                user_input,
                model=model,
                tokenizer=tokenizer,
                device=device,
                explainer=explainer,
                sample_id=sample_id
            )
            print_shap_summary(exp_res)
        except Exception as err:
            print(f"Error computing SHAP explanation: {err}")
