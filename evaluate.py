"""
Model Evaluation Module for Explainable Sentiment Analysis using BERT
Evaluates fine-tuned BERT model ONLY on the unseen test set (15%), computes Accuracy, Precision,
Recall, Macro & Weighted F1-scores, generates classification reports, and evaluates
General-Domain and Financial-Domain test samples SEPARATELY with individual confusion matrices.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from transformers import BertForSequenceClassification, BertTokenizerFast

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import load_and_preprocess_data, split_data, SentimentDataset, LABEL_MAP


def plot_and_save_confusion_matrix(cm, target_names, title, save_path):
    """Utility to generate and save a publication-quality confusion matrix heatmap."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Sentiment Label", fontsize=12)
    plt.ylabel("Actual True Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix visualization to: {save_path}")


def compute_domain_metrics(labels, preds, target_names, domain_name=""):
    """Computes comprehensive quantitative evaluation metrics for a specific subset."""
    acc = accuracy_score(labels, preds)
    macro_precision = precision_score(labels, preds, average="macro", zero_division=0)
    macro_recall = recall_score(labels, preds, average="macro", zero_division=0)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
    clf_report = classification_report(
        labels,
        preds,
        target_names=target_names,
        labels=[0, 1, 2],
        digits=4,
        zero_division=0
    )

    print(f"\n{'='*50}", flush=True)
    print(f"EVALUATION METRICS: {domain_name.upper()}", flush=True)
    print(f"{'='*50}", flush=True)
    print(f"Sample Count     : {len(labels)}", flush=True)
    print(f"Accuracy         : {acc * 100:.2f}%", flush=True)
    print(f"Macro Precision : {macro_precision * 100:.2f}%", flush=True)
    print(f"Macro Recall    : {macro_recall * 100:.2f}%", flush=True)
    print(f"Macro F1-score  : {macro_f1 * 100:.2f}%", flush=True)
    print(f"Weighted F1     : {f1_weighted * 100:.2f}%", flush=True)
    print(f"{'-'*50}", flush=True)
    print("Classification Report:", flush=True)
    print(clf_report, flush=True)

    return {
        "accuracy": acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": precision_weighted,
        "weighted_recall": recall_weighted,
        "weighted_f1": f1_weighted,
        "classification_report": clf_report,
        "confusion_matrix": cm
    }


def evaluate_test_set(
    model_dir="models/bert_sentiment_model",
    test_df=None,
    batch_size=32,
    max_len=64,
    save_dir="results/confusion_matrix"
):
    """
    Evaluates saved BERT model ONLY on unseen test set (15%) and generates
    both overall and domain-separated (General vs. Financial) performance reports.
    """
    print("==================================================", flush=True)
    print("STEP 6: UNSEEN DUAL-DOMAIN TEST SET EVALUATION", flush=True)
    print("==================================================", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Hardware Device: {device}", flush=True)

    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model directory '{model_dir}' not found. Please fine-tune BERT model first.")

    print(f"Loading fine-tuned BERT model and tokenizer from {model_dir}...", flush=True)
    tokenizer = BertTokenizerFast.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    # Load test dataset if not directly passed
    if test_df is None:
        processed_csv = os.path.join("data", "processed", "processed_sentiment_data.csv")
        if os.path.exists(processed_csv):
            df = pd.read_csv(processed_csv)
        else:
            df = load_and_preprocess_data()
        _, _, test_df = split_data(df, test_size=0.15, val_size=0.15)

    print(f"\nEvaluating on UNSEEN Test Set ({len(test_df)} samples total)...", flush=True)
    test_dataset = SentimentDataset(
        test_df["text"].values,
        test_df["sentiment"].values,
        tokenizer,
        max_len=max_len
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    num_batches = len(test_loader)

    all_preds = []
    all_labels = []

    print(f"Starting test evaluation pass across {num_batches} batches...", flush=True)
    with torch.no_grad():
        for step, batch in enumerate(test_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

            if step % 25 == 0 or step == num_batches:
                pct = (step / num_batches) * 100.0
                print(f"  Test Batch [{step:3d}/{num_batches:3d}] ({pct:5.1f}%) processed", flush=True)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_domains = np.array(test_df["domain"].values)

    target_names = ["Negative", "Neutral", "Positive"]
    os.makedirs(save_dir, exist_ok=True)

    # 1. Overall Evaluation
    overall_metrics = compute_domain_metrics(all_labels, all_preds, target_names, "Overall (Combined Test Set)")
    plot_and_save_confusion_matrix(
        overall_metrics["confusion_matrix"],
        target_names,
        "BERT Sentiment Classifier - Combined Confusion Matrix",
        os.path.join(save_dir, "confusion_matrix_overall.png")
    )
    # Also save as confusion_matrix.png for backward compatibility
    plot_and_save_confusion_matrix(
        overall_metrics["confusion_matrix"],
        target_names,
        "BERT Sentiment Classifier - Combined Confusion Matrix",
        os.path.join(save_dir, "confusion_matrix.png")
    )

    # 2. General-Domain Separate Evaluation
    gen_mask = (all_domains == "general")
    if np.any(gen_mask):
        gen_metrics = compute_domain_metrics(all_labels[gen_mask], all_preds[gen_mask], target_names, "General Everyday Domain")
        plot_and_save_confusion_matrix(
            gen_metrics["confusion_matrix"],
            target_names,
            "BERT Sentiment Classifier - General Domain Confusion Matrix",
            os.path.join(save_dir, "confusion_matrix_general.png")
        )
    else:
        gen_metrics = None

    # 3. Financial-Domain Separate Evaluation
    fin_mask = (all_domains == "financial")
    if np.any(fin_mask):
        fin_metrics = compute_domain_metrics(all_labels[fin_mask], all_preds[fin_mask], target_names, "Financial News Domain")
        plot_and_save_confusion_matrix(
            fin_metrics["confusion_matrix"],
            target_names,
            "BERT Sentiment Classifier - Financial Domain Confusion Matrix",
            os.path.join(save_dir, "confusion_matrix_financial.png")
        )
    else:
        fin_metrics = None

    # Consolidated Comparison Summary Table
    print("\n" + "="*65)
    print("CONSOLIDATED DUAL-DOMAIN EVALUATION SUMMARY")
    print("="*65)
    print(f"{'Domain':<20} | {'Accuracy':<10} | {'Macro Prec':<12} | {'Macro Rec':<10} | {'Macro F1':<10}")
    print("-" * 65)
    print(f"{'Overall Combined':<20} | {overall_metrics['accuracy']*100:6.2f}%    | {overall_metrics['macro_precision']*100:6.2f}%      | {overall_metrics['macro_recall']*100:6.2f}%   | {overall_metrics['macro_f1']*100:6.2f}%")
    if gen_metrics:
        print(f"{'General Domain':<20} | {gen_metrics['accuracy']*100:6.2f}%    | {gen_metrics['macro_precision']*100:6.2f}%      | {gen_metrics['macro_recall']*100:6.2f}%   | {gen_metrics['macro_f1']*100:6.2f}%")
    if fin_metrics:
        print(f"{'Financial Domain':<20} | {fin_metrics['accuracy']*100:6.2f}%    | {fin_metrics['macro_precision']*100:6.2f}%      | {fin_metrics['macro_recall']*100:6.2f}%   | {fin_metrics['macro_f1']*100:6.2f}%")
    print("="*65)

    return {
        "overall": overall_metrics,
        "general": gen_metrics,
        "financial": fin_metrics
    }


if __name__ == "__main__":
    evaluate_test_set()
