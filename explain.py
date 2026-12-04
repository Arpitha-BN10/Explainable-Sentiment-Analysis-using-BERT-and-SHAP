"""
SHAP Explainability Module for Explainable Sentiment Analysis using BERT
Calculates word-level SHAP values for fine-tuned BERT sentiment predictions,
specifically for the predicted sentiment class (Positive, Negative, or Neutral).
Highlights top sentiment-bearing words strongly supporting the predicted sentiment,
filters out grammatical stopwords and neutral domain filler words, separates opposing words
into an optional contextual section, and generates clean visual SHAP contribution charts.
"""

import os
import re
import sys
import datetime
import tempfile
import numpy as np
import pandas as pd

# Configure a writable directory for Matplotlib cache to avoid warnings
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import shap
from transformers import BertForSequenceClassification, BertTokenizerFast

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict import load_model_and_tokenizer, predict_sentiment, print_prediction_summary
from data_preprocessing import LABEL_MAP

# Comprehensive list of grammatical stopwords, function words, and generic reporting/domain fillers
STOPWORDS = {
    # Articles
    "a", "an", "the",
    # Conjunctions
    "and", "but", "or", "nor", "so", "yet", "because", "as", "although", "if", "while",
    # Prepositions
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "about", "into", "through",
    "after", "before", "under", "between", "during", "without", "within", "against", "over",
    # Pronouns
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "this", "that",
    "these", "those", "what", "which", "who", "whom", "whose",
    # Auxiliary & Copular Verbs
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must",
    # Common functional adverbs & quantifiers
    "very", "really", "just", "also", "too", "here", "there", "then", "now", "such", "than",
    "only", "more", "most", "some", "any", "all", "each", "both", "few",
    # Domain-specific generic entity and reporting fillers (non-sentiment)
    "company", "companies", "firm", "firms", "corp", "corporation", "inc", "ltd", "group",
    "reported", "reporting", "reports", "report", "said", "says", "saying", "stated", "states",
    "announced", "announces", "announcing", "announcement", "according"
}


def sanitize_filename(name):
    """Sanitizes a string for use as a safe filename across operating systems."""
    sanitized = re.sub(r'[\\/*?:"<>|\s]+', '_', str(name))
    sanitized = re.sub(r'_+', '_', sanitized).strip('._')
    return sanitized


def create_shap_prediction_pipeline(model, tokenizer, device):
    """
    Creates a text-based probability prediction pipeline compatible with SHAP.
    Input: list of strings [text_1, text_2, ...]
    Output: numpy array of shape (N, 3) containing class probabilities.
    """
    def predict_probs(texts):
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        elif isinstance(texts, str):
            texts = [texts]

        texts = [str(t) for t in texts]

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        return probs

    return predict_probs


class AdaptiveShapExplainer:
    """
    Wrapper around SHAP Explainer supporting both word-level regex masking (for clean,
    unfragmented word evaluation on multi-word inputs) and tokenizer masking (for single-word
    fallback without partition clustering exceptions).
    """
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.predict_probs_fn = create_shap_prediction_pipeline(model, tokenizer, device)
        class_names = ["Negative", "Neutral", "Positive"]
        self.explainer_word = shap.Explainer(
            self.predict_probs_fn,
            masker=shap.maskers.Text(r'\W+'),
            output_names=class_names
        )
        self.explainer_tok = shap.Explainer(
            self.predict_probs_fn,
            masker=shap.maskers.Text(tokenizer, collapse_mask_token=True),
            output_names=class_names
        )

    def __call__(self, texts, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        # Check if all texts contain at least 2 alphanumeric words
        if all(len(re.findall(r'\w+', str(t))) >= 2 for t in texts):
            return self.explainer_word(texts, **kwargs)
        return self.explainer_tok(texts, **kwargs)


def get_shap_explainer(model, tokenizer, device):
    """
    Instantiates SHAP Explainer using natural language masking.
    Handles multi-class probability outputs for:
      - Class 0: Negative
      - Class 1: Neutral
      - Class 2: Positive
    """
    return AdaptiveShapExplainer(model, tokenizer, device)


def extract_word_contributions(raw_tokens, token_shap_values):
    """
    Extracts word-level SHAP contributions from explainer tokens.
    - Recombines subword tokens (if split) by concatenating pieces and summing their
      SHAP values via Shapley additivity.
    - Filters out pure punctuation tokens (e.g. '.', ',', '!', '?') and special tokens
      ([CLS], [SEP], [PAD]) so only legitimate words are included.
    - Preserves exact SHAP values computed by the explainer.
    """
    word_contributions = []
    curr_word = ""
    curr_val = 0.0

    for token, val in zip(raw_tokens, token_shap_values):
        token_str = str(token)
        if not token_str or token_str in ["[CLS]", "[SEP]", "[PAD]", "[UNK]"]:
            continue

        # If token is pure punctuation (contains no alphanumeric characters)
        if not any(c.isalnum() for c in token_str):
            if curr_word:
                clean_w = curr_word.strip()
                if clean_w and any(c.isalnum() for c in clean_w):
                    word_contributions.append((clean_w, float(curr_val)))
                curr_word = ""
                curr_val = 0.0
            continue

        curr_word += token_str
        curr_val += float(val)

        # Word boundary reached (whitespace in token)
        if token_str.endswith(" ") or token_str.endswith("\t") or token_str.endswith("\n"):
            clean_w = curr_word.strip()
            if clean_w and any(c.isalnum() for c in clean_w):
                word_contributions.append((clean_w, float(curr_val)))
            curr_word = ""
            curr_val = 0.0

    if curr_word:
        clean_w = curr_word.strip()
        if clean_w and any(c.isalnum() for c in clean_w):
            word_contributions.append((clean_w, float(curr_val)))

    return word_contributions


def generate_shap_plot(text, pred_res, supporting_words, opposing_words, plot_path):
    """
    Generates a clear SHAP visualization showing words supporting the predicted sentiment
    and their contribution scores, with opposing words in a distinct optional section.
    """
    pred_sentiment = pred_res["predicted_sentiment"]
    confidence = pred_res["confidence"]

    # Sentiment header color
    sentiment_color = "#27ae60" if pred_sentiment == "Positive" else (
        "#c0392b" if pred_sentiment == "Negative" else "#2980b9"
    )

    display_text = text.replace('\n', ' ')
    if len(display_text) > 70:
        display_text = display_text[:67] + "..."

    has_supporting = len(supporting_words) > 0
    has_opposing = len(opposing_words) > 0

    if not has_supporting and not has_opposing:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, f"No significant sentiment word contributions found for '{pred_sentiment}'",
                ha="center", va="center", fontsize=11)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        return

    n_sup = len(supporting_words)
    n_opp = len(opposing_words) if has_opposing else 0

    if has_opposing:
        # Two subplots: Main Supporting Words at Top, Opposing Words at Bottom
        height_ratio_sup = max(2, n_sup)
        height_ratio_opp = max(2, n_opp)
        total_height = max(5.5, (n_sup + n_opp) * 0.45 + 2.5)

        fig, (ax_sup, ax_opp) = plt.subplots(
            nrows=2,
            ncols=1,
            figsize=(10, total_height),
            gridspec_kw={"height_ratios": [height_ratio_sup, height_ratio_opp]}
        )
    else:
        total_height = max(4.0, n_sup * 0.5 + 2.0)
        fig, ax_sup = plt.subplots(nrows=1, ncols=1, figsize=(10, total_height))
        ax_opp = None

    fig.suptitle(
        f"SHAP Explanation — Predicted Sentiment: {pred_sentiment} ({confidence:.2f}% Confidence)\nInput: \"{display_text}\"",
        fontsize=12,
        fontweight="bold",
        color=sentiment_color,
        y=0.98
    )

    # 1. Main Supporting Words Subplot
    if has_supporting:
        words_sup = [w for w, _ in supporting_words]
        scores_sup = [s for _, s in supporting_words]
        y_pos = range(len(words_sup))

        bars = ax_sup.barh(y_pos, scores_sup, color="#2ecc71", edgecolor="#27ae60", height=0.6, linewidth=1)
        ax_sup.set_yticks(y_pos)
        ax_sup.set_yticklabels(words_sup, fontsize=11, fontweight="bold")
        ax_sup.invert_yaxis()  # Highest contribution at the top
        ax_sup.set_xlabel(
            f"Positive SHAP Contribution toward '{pred_sentiment}' (Higher = Stronger Support)",
            fontsize=10,
            fontweight="bold"
        )
        ax_sup.set_title(
            f"MAIN EXPLANATION: Sentiment Words Supporting '{pred_sentiment}' Sentiment",
            fontsize=11,
            fontweight="bold",
            pad=8,
            loc="left",
            color="#27ae60"
        )
        ax_sup.grid(axis="x", linestyle="--", alpha=0.5)

        max_val = max(scores_sup)
        ax_sup.set_xlim(0, max_val * 1.25 if max_val > 0 else 1.0)

        # Annotate exact SHAP values on bars
        for bar, score in zip(bars, scores_sup):
            width = bar.get_width()
            ax_sup.text(
                width + (max_val * 0.02 if max_val > 0 else 0.01),
                bar.get_y() + bar.get_height() / 2,
                f"+{score:.4f}",
                va="center",
                ha="left",
                fontsize=10,
                fontweight="bold",
                color="#1e8449"
            )
    else:
        ax_sup.text(0.5, 0.5, f"No sentiment words positively supporting '{pred_sentiment}'",
                    ha="center", va="center", fontsize=11)
        ax_sup.axis("off")

    # 2. Opposing Words Subplot (Optional Section)
    if has_opposing and ax_opp is not None:
        words_opp = [w for w, _ in opposing_words]
        scores_opp = [s for _, s in opposing_words]
        y_pos_opp = range(len(words_opp))

        bars_opp = ax_opp.barh(y_pos_opp, scores_opp, color="#e74c3c", edgecolor="#c0392b", height=0.6, linewidth=1)
        ax_opp.set_yticks(y_pos_opp)
        ax_opp.set_yticklabels(words_opp, fontsize=10)
        ax_opp.invert_yaxis()
        ax_opp.set_xlabel(
            f"Negative SHAP Contribution toward '{pred_sentiment}' (Opposing Impact)",
            fontsize=10
        )
        ax_opp.set_title(
            f"[OPTIONAL CONTEXT] Opposing Words (Pulled toward Other Classes)",
            fontsize=10,
            fontstyle="italic",
            pad=8,
            loc="left",
            color="#c0392b"
        )
        ax_opp.grid(axis="x", linestyle="--", alpha=0.5)

        min_val = min(scores_opp)
        ax_opp.set_xlim(min_val * 1.3 if min_val < 0 else -1.0, 0)

        # Annotate exact SHAP values on opposing bars
        for bar, score in zip(bars_opp, scores_opp):
            width = bar.get_width()
            ax_opp.text(
                width + (min_val * 0.02 if min_val < 0 else -0.01),
                bar.get_y() + bar.get_height() / 2,
                f"{score:.4f}",
                va="center",
                ha="right",
                fontsize=9,
                color="#922b21"
            )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, dpi=300)
    plt.close(fig)


def explain_sentiment(
    text,
    model=None,
    tokenizer=None,
    device=None,
    explainer=None,
    model_dir="models/bert_sentiment_model",
    save_dir="results/shap",
    sample_id=None,
    filter_stopwords=True
):
    """
    Computes word-level SHAP values specifically for the predicted sentiment class.
    Identifies sentiment-bearing words supporting and opposing the predicted sentiment,
    filters out generic stopwords / domain filler words, and generates a visual SHAP plot.

    Returns dict containing:
        - text: Input raw text
        - prediction: Sentiment prediction result dict
        - tokens: Extracted words list
        - shap_values: Word SHAP values for predicted class
        - supporting_words: List of (word, score) supporting predicted class (highest first)
        - opposing_words: List of (word, score) opposing predicted class
        - all_supporting_words: Full unfiltered list of supporting words
        - all_opposing_words: Full unfiltered list of opposing words
        - plot_path: Path to saved visual SHAP plot
    """
    if model is None or tokenizer is None:
        model, tokenizer, device = load_model_and_tokenizer(model_dir=model_dir, device=device)
    elif device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: Obtain BERT prediction & confidence
    pred_res = predict_sentiment(text, model=model, tokenizer=tokenizer, device=device, model_dir=model_dir)
    pred_class_idx = pred_res["predicted_class_id"]
    pred_class_name = pred_res["predicted_sentiment"]

    # Step 2: Initialize SHAP Explainer if not provided
    if explainer is None:
        explainer = get_shap_explainer(model, tokenizer, device)

    # Step 3: Run SHAP explanation
    shap_explanation = explainer([text])

    # Extract tokens and SHAP values corresponding to actual predicted class
    # Dimension structure: shap_explanation.values is (batch_size, num_tokens, num_classes)
    raw_tokens = shap_explanation.data[0]
    token_shap_values = shap_explanation.values[0, :, pred_class_idx]

    # Reconstruct words from tokens and compute word-level SHAP contributions
    word_scores = extract_word_contributions(raw_tokens, token_shap_values)

    # All supporting and opposing words before stopword filtering
    all_supporting = [t for t in word_scores if t[1] > 0.0001]
    all_opposing = [t for t in word_scores if t[1] < -0.0001]
    all_supporting.sort(key=lambda x: x[1], reverse=True)
    all_opposing.sort(key=lambda x: x[1])

    # Filter out stopwords and neutral domain filler words to highlight true sentiment words
    if filter_stopwords:
        content_supporting = [w for w in all_supporting if w[0].lower() not in STOPWORDS]
        content_opposing = [w for w in all_opposing if w[0].lower() not in STOPWORDS]

        # Fall back to unfiltered if filtering leaves no words
        supporting_words = content_supporting if content_supporting else all_supporting
        opposing_words = content_opposing
    else:
        supporting_words = all_supporting
        opposing_words = all_opposing

    # Step 4: Generate visual SHAP feature contribution bar plot
    os.makedirs(save_dir, exist_ok=True)

    if sample_id is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        slug = sanitize_filename(text)[:25].strip('_')
        safe_sample_id = f"sample_{timestamp}_{slug}" if slug else f"sample_{timestamp}"
    else:
        safe_sample_id = sanitize_filename(sample_id)
        if not safe_sample_id:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_sample_id = f"sample_{timestamp}"

    plot_filename = f"shap_explanation_{safe_sample_id}.png"
    plot_path = os.path.join(save_dir, plot_filename)

    # Ensure unique filename without overwriting earlier explanations
    counter = 1
    while os.path.exists(plot_path):
        plot_filename = f"shap_explanation_{safe_sample_id}_{counter}.png"
        plot_path = os.path.join(save_dir, plot_filename)
        counter += 1

    generate_shap_plot(text, pred_res, supporting_words, opposing_words, plot_path)

    result_summary = {
        "text": text,
        "prediction": pred_res,
        "tokens": [t[0] for t in word_scores],
        "shap_values": [t[1] for t in word_scores],
        "supporting_words": supporting_words,
        "opposing_words": opposing_words,
        "all_supporting_words": all_supporting,
        "all_opposing_words": all_opposing,
        "plot_path": plot_path
    }

    return result_summary


def print_shap_summary(exp_res):
    """
    Prints token/word-level SHAP explanation results, highlighting words supporting
    the predicted sentiment class, with an optional section for opposing words.
    """
    pred = exp_res["prediction"]
    pred_sentiment = pred["predicted_sentiment"]
    conf = pred["confidence"]
    sup = exp_res["supporting_words"]
    opp = exp_res["opposing_words"]

    print("--------------------------------------------------")
    print(f"SHAP EXPLANATION (Predicted Sentiment: '{pred_sentiment.upper()}')")
    print(f"Confidence Score:    {conf:.2f}%")
    print("--------------------------------------------------")
    print(f"MAIN EXPLANATION — Top Words SUPPORTING '{pred_sentiment}' Sentiment:")
    if sup:
        for rank, (word, val) in enumerate(sup[:5], start=1):
            tag = " (Strongest Contributor)" if rank == 1 else ""
            print(f"  {rank}. \"{word}\" (SHAP impact: +{val:.4f}){tag}")
    else:
        print("  (No words with positive contribution found)")

    if opp:
        print(f"\n[OPTIONAL CONTEXT] Words OPPOSING '{pred_sentiment}' Sentiment:")
        for word, val in opp[:5]:
            print(f"  - \"{word}\" (SHAP impact: {val:.4f})")

    print(f"\nSaved SHAP Visualization: {exp_res['plot_path']}")
    print("--------------------------------------------------")


def print_explanation_summary(exp_res):
    """
    Prints comprehensive structured BERT prediction and SHAP explanation report,
    clearly displaying the predicted sentiment above the explanation and highlighting
    the words that strongly support the model's predicted sentiment.
    """
    pred = exp_res["prediction"]
    pred_sentiment = pred["predicted_sentiment"]
    conf = pred["confidence"]
    sup = exp_res["supporting_words"]
    opp = exp_res["opposing_words"]

    print("==================================================")
    print("BERT PREDICTION & SHAP EXPLANATION SUMMARY")
    print("==================================================")
    print(f"Input Text:            \"{exp_res['text']}\"")
    print(f"Predicted Sentiment:   {pred_sentiment.upper()} (Label ID: {pred['predicted_class_id']})")
    print(f"Confidence Score:      {conf:.2f}%\n")
    print("Class Probabilities:")
    print(f"  Negative (0): {pred['probabilities']['Negative']:.2f}%")
    print(f"  Neutral  (1): {pred['probabilities']['Neutral']:.2f}%")
    print(f"  Positive (2): {pred['probabilities']['Positive']:.2f}%\n")

    print("--------------------------------------------------")
    print(f"MAIN SHAP EXPLANATION (Target Class: '{pred_sentiment}')")
    print("--------------------------------------------------")
    print(f"Top Words SUPPORTING '{pred_sentiment}' Sentiment (Positive SHAP Contribution):")
    if sup:
        for rank, (word, val) in enumerate(sup[:5], start=1):
            tag = " (Strongest Contributor)" if rank == 1 else ""
            print(f"  {rank}. \"{word}\" -> SHAP Value: +{val:.4f}{tag}")
    else:
        print("  (No words with positive contribution to predicted class found)")

    if opp:
        print("\n--------------------------------------------------")
        print(f"[OPTIONAL CONTEXT] Words OPPOSING '{pred_sentiment}' Sentiment")
        print("--------------------------------------------------")
        print("Words Pulled Toward Other Classes (Negative SHAP Impact):")
        for word, val in opp[:5]:
            print(f"  - \"{word}\" -> SHAP Value: {val:.4f}")

    print(f"\nSaved SHAP Visualization: {exp_res['plot_path']}")
    print("==================================================\n")


def explain_text(
    text,
    model=None,
    tokenizer=None,
    device=None,
    explainer=None,
    model_dir="models/bert_sentiment_model",
    save_dir="results/shap",
    sample_id=None,
    print_summary=True,
    filter_stopwords=True
):
    """
    Directly explains the provided text without prompting for user input.
    Optionally prints the SHAP explanation summary.
    Returns the explanation result dictionary.
    """
    exp_res = explain_sentiment(
        text=text,
        model=model,
        tokenizer=tokenizer,
        device=device,
        explainer=explainer,
        model_dir=model_dir,
        save_dir=save_dir,
        sample_id=sample_id,
        filter_stopwords=filter_stopwords
    )
    if print_summary:
        print_explanation_summary(exp_res)
    return exp_res


def interactive_explanation_loop(
    model_dir="models/bert_sentiment_model",
    save_dir="results/shap",
    device=None
):
    """
    Runs an interactive loop prompting the user for text,
    predicting sentiment, computing word-level SHAP values, printing summary,
    and saving individual SHAP visualization plots.
    """
    print("==================================================")
    print("INTERACTIVE BERT + SHAP SENTIMENT EXPLAINER")
    print("==================================================")
    print("Loading fine-tuned BERT model and SHAP explainer...")

    model, tokenizer, device = load_model_and_tokenizer(model_dir=model_dir, device=device)
    explainer = get_shap_explainer(model, tokenizer, device)

    print(f"Model and SHAP explainer ready on device: {device}")
    print("Enter text to analyze sentiment with word-level SHAP explanation.")
    print("Type 'exit', 'quit', or 'q' to quit.\n")

    input_count = 0
    while True:
        try:
            user_input = input("Enter text (or type 'exit' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive explanation.")
            break

        if user_input.lower() in ["exit", "quit", "q"]:
            print("Exiting interactive explanation.")
            break

        if not user_input:
            print("Warning: Input text cannot be empty. Please enter text.\n")
            continue

        input_count += 1
        print(f"\nAnalyzing input #{input_count} with BERT and SHAP...")

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = sanitize_filename(user_input)[:20].strip('_')
        if slug:
            sample_id = f"interactive_{input_count}_{slug}_{timestamp}"
        else:
            sample_id = f"interactive_{input_count}_{timestamp}"

        try:
            exp_res = explain_sentiment(
                user_input,
                model=model,
                tokenizer=tokenizer,
                device=device,
                explainer=explainer,
                model_dir=model_dir,
                save_dir=save_dir,
                sample_id=sample_id
            )
            print_explanation_summary(exp_res)
        except Exception as err:
            print(f"Error explaining input #{input_count}: {err}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Direct execution with command line text argument
        direct_text = " ".join(sys.argv[1:])
        exp = explain_sentiment(direct_text)
        print_explanation_summary(exp)
    else:
        # Standalone interactive mode
        interactive_explanation_loop()
