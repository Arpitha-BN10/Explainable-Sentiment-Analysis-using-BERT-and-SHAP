"""
Data Preprocessing Module for Explainable Sentiment Analysis using BERT
Handles dual-domain dataset loading (General Everyday + Financial News),
cleaning, standardization, class imbalance management, joint domain-sentiment
stratified splitting (70% Train / 15% Val / 15% Test), and PyTorch Dataset creation.
"""

import os
import sys
import urllib.request
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from transformers import BertTokenizerFast

# Ensure src directory is in sys.path for direct script and module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 3-Class Label Mapping Dictionary
LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
REVERSE_LABEL_MAP = {"Negative": 0, "Neutral": 1, "Positive": 2}


class SentimentDataset(Dataset):
    """
    PyTorch Dataset wrapper for BERT sequence classification.
    """
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "text": text,
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


def download_public_dataset_fallback(raw_path="data/raw/raw_sentiment_data.csv"):
    """
    Downloads a real, publicly available 3-class English financial sentiment dataset
    (Financial PhraseBank 3-class dataset) if Hugging Face datasets library is offline.
    """
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    if os.path.exists(raw_path):
        print(f"Loading cached raw financial dataset from: {raw_path}")
        return pd.read_csv(raw_path)

    print("Downloading Financial PhraseBank 3-class dataset from public repository...")
    url = "https://raw.githubusercontent.com/pyppl/FinancialPhraseBank-v1.0/master/Sentences_AllAgree.txt"
    try:
        urllib.request.urlretrieve(url, raw_path)
        records = []
        with open(raw_path, "r", encoding="latin-1") as f:
            for line in f:
                if "@" in line:
                    parts = line.strip().rsplit("@", 1)
                    if len(parts) == 2:
                        records.append({"text": parts[0].strip(), "sentiment_raw": parts[1].strip()})
        df = pd.DataFrame(records)
        mapping = {"negative": 0, "neutral": 1, "positive": 2}
        df["sentiment"] = df["sentiment_raw"].map(mapping)
        df["domain"] = "financial"
        df = df[["text", "sentiment", "domain"]].dropna().reset_index(drop=True)
        csv_save = os.path.join(os.path.dirname(raw_path), "processed_phrasebank.csv")
        df.to_csv(csv_save, index=False)
        print(f"Downloaded and parsed {len(df)} real financial records to {csv_save}")
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to download public dataset fallback: {e}")


def load_financial_dataset():
    """
    Loads and standardizes the Twitter Financial News Sentiment dataset.
    Standardized Labels:
      0: Negative (Bearish)
      1: Neutral
      2: Positive (Bullish)
    Domain: 'financial'
    """
    print("\n--- Loading Financial Sentiment Dataset ---")
    df_fin = None
    cache_path = os.path.join("data", "raw", "raw_financial_dataset.csv")

    if os.path.exists(cache_path):
        print(f"Loading cached raw financial dataset from: {cache_path}")
        df_fin = pd.read_csv(cache_path)
    else:
        try:
            from datasets import load_dataset
            print("Fetching 'zeroshot/twitter-financial-news-sentiment' from Hugging Face...")
            dataset = load_dataset("zeroshot/twitter-financial-news-sentiment")
            df_train = pd.DataFrame(dataset["train"])
            df_val = pd.DataFrame(dataset["validation"]) if "validation" in dataset else pd.DataFrame()
            full_df = pd.concat([df_train, df_val], ignore_index=True)

            # Map HF labels (0: Bearish -> 0, 1: Bullish -> 2, 2: Neutral -> 1)
            hf_to_standard = {0: 0, 2: 1, 1: 2}
            full_df["sentiment"] = full_df["label"].map(hf_to_standard)
            full_df["domain"] = "financial"
            df_fin = full_df[["text", "sentiment", "domain"]].dropna().reset_index(drop=True)

            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            df_fin.to_csv(cache_path, index=False)
            print(f"Successfully loaded and cached {len(df_fin)} financial records to {cache_path}")
        except Exception as e:
            print(f"Hugging Face financial dataset load failed ({e}). Falling back to Financial PhraseBank...")
            df_fin = download_public_dataset_fallback()

    df_fin["domain"] = "financial"
    return df_fin


def load_general_dataset(max_samples=12000, random_state=42):
    """
    Loads and standardizes CardiffNLP's TweetEval Sentiment dataset for general everyday text.
    Standardized Labels:
      0: Negative
      1: Neutral
      2: Positive
    Domain: 'general'
    """
    print("\n--- Loading General-Domain Sentiment Dataset ---")
    df_gen = None
    cache_path = os.path.join("data", "raw", "raw_general_dataset.csv")

    if os.path.exists(cache_path):
        print(f"Loading cached raw general dataset from: {cache_path}")
        df_gen = pd.read_csv(cache_path)
    else:
        try:
            from datasets import load_dataset
            print("Fetching 'cardiffnlp/tweet_eval' (config: 'sentiment') from Hugging Face...")
            dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
            df_train = pd.DataFrame(dataset["train"])
            df_val = pd.DataFrame(dataset["validation"]) if "validation" in dataset else pd.DataFrame()
            df_test = pd.DataFrame(dataset["test"]) if "test" in dataset else pd.DataFrame()
            full_df = pd.concat([df_train, df_val, df_test], ignore_index=True)

            # TweetEval sentiment labels: 0: negative, 1: neutral, 2: positive (exact 1-to-1 match)
            full_df = full_df.rename(columns={"label": "sentiment"})
            full_df["domain"] = "general"
            df_gen = full_df[["text", "sentiment", "domain"]].dropna().reset_index(drop=True)

            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            df_gen.to_csv(cache_path, index=False)
            print(f"Successfully loaded and cached {len(df_gen)} general records to {cache_path}")
        except Exception as e:
            print(f"Error loading general dataset from Hugging Face: {e}")
            raise RuntimeError(
                f"Could not load CardiffNLP TweetEval dataset. Please ensure network connectivity: {e}"
            )

    df_gen["domain"] = "general"

    # Handle class balance for general domain: sample balanced subset across classes
    if max_samples is not None and len(df_gen) > max_samples:
        per_class = max_samples // 3
        print(f"Sampling balanced general-domain subset: {per_class} per class (~{max_samples} total)...")
        subsets = []
        for cls_id in [0, 1, 2]:
            cls_df = df_gen[df_gen["sentiment"] == cls_id]
            sample_size = min(len(cls_df), per_class)
            subsets.append(cls_df.sample(sample_size, random_state=random_state))
        df_gen = pd.concat(subsets, ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    return df_gen


def load_and_preprocess_data(
    raw_csv_path=None,
    processed_dir="data/processed",
    max_general_samples=12000,
    random_state=42
):
    """
    Loads, cleans, combines, and standardizes both financial and general sentiment datasets.
    Produces a unified dataset containing:
      - text: Input sentence / tweet
      - sentiment: 0 (Negative), 1 (Neutral), 2 (Positive)
      - sentiment_name: 'Negative', 'Neutral', 'Positive'
      - domain: 'financial' or 'general'
    """
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    print("==================================================")
    print("STEP 1: DUAL-DOMAIN DATASET LOADING & COMBINATION")
    print("==================================================")

    # 1. Load Financial Dataset
    df_fin = load_financial_dataset()
    print(f"Financial dataset raw samples: {len(df_fin)}")

    # 2. Load General Dataset
    df_gen = load_general_dataset(max_samples=max_general_samples, random_state=random_state)
    print(f"General dataset selected samples: {len(df_gen)}")

    # 3. Combine Datasets
    combined_df = pd.concat([df_fin, df_gen], ignore_index=True)

    # Standardize column names
    text_col = [c for c in combined_df.columns if c.lower() in ["text", "review", "sentence", "headline"]][0]
    sent_col = [c for c in combined_df.columns if c.lower() in ["sentiment", "label", "target"]][0]
    combined_df = combined_df.rename(columns={text_col: "text", sent_col: "sentiment"})

    if "domain" not in combined_df.columns:
        combined_df["domain"] = "unknown"

    print("\n--------------------------------------------------")
    print("STEP 2: DATA CLEANING, VALIDATION & DEDUPLICATION")
    print("--------------------------------------------------")
    initial_count = len(combined_df)
    print(f"Initial combined records: {initial_count}")

    # Drop null values
    combined_df = combined_df.dropna(subset=["text", "sentiment", "domain"]).reset_index(drop=True)

    # Clean text: normalize whitespace, remove invalid/empty text
    combined_df["text"] = combined_df["text"].astype(str).str.strip()
    combined_df = combined_df[combined_df["text"].str.len() > 3].reset_index(drop=True)

    # Deduplicate text across the entire combined dataset to prevent data leakage
    combined_df = combined_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    final_count = len(combined_df)
    print(f"Records after removing nulls, invalid text, and duplicates: {final_count} (removed {initial_count - final_count})")

    # Encode sentiment
    combined_df["sentiment"] = combined_df["sentiment"].astype(int)
    combined_df["sentiment_name"] = combined_df["sentiment"].map(LABEL_MAP)

    # Print comprehensive statistics
    print("\n=== COMBINED DATASET STATISTICS ===")
    print(f"Total Cleaned Records: {len(combined_df)}")
    print(f"Financial Domain Samples: {len(combined_df[combined_df['domain'] == 'financial'])} ({len(combined_df[combined_df['domain'] == 'financial'])/len(combined_df)*100:.2f}%)")
    print(f"General Domain Samples:   {len(combined_df[combined_df['domain'] == 'general'])} ({len(combined_df[combined_df['domain'] == 'general'])/len(combined_df)*100:.2f}%)")

    print("\nOverall Class Distribution:")
    for label_id in [0, 1, 2]:
        name = LABEL_MAP[label_id]
        cnt = (combined_df["sentiment"] == label_id).sum()
        pct = cnt / len(combined_df) * 100.0
        print(f"  [{label_id}] {name:8s}: {cnt:5d} ({pct:5.2f}%)")

    print("\nFinancial Domain Class Breakdown:")
    df_f = combined_df[combined_df["domain"] == "financial"]
    for label_id in [0, 1, 2]:
        name = LABEL_MAP[label_id]
        cnt = (df_f["sentiment"] == label_id).sum()
        pct = cnt / len(df_f) * 100.0 if len(df_f) > 0 else 0
        print(f"  [{label_id}] {name:8s}: {cnt:5d} ({pct:5.2f}%)")

    print("\nGeneral Domain Class Breakdown:")
    df_g = combined_df[combined_df["domain"] == "general"]
    for label_id in [0, 1, 2]:
        name = LABEL_MAP[label_id]
        cnt = (df_g["sentiment"] == label_id).sum()
        pct = cnt / len(df_g) * 100.0 if len(df_g) > 0 else 0
        print(f"  [{label_id}] {name:8s}: {cnt:5d} ({pct:5.2f}%)")

    # Save processed unified dataset
    processed_csv = os.path.join(processed_dir, "processed_sentiment_data.csv")
    combined_df.to_csv(processed_csv, index=False)
    print(f"\nProcessed combined dataset saved to: {processed_csv}")

    return combined_df


def split_data(df, test_size=0.15, val_size=0.15, random_state=42):
    """
    Performs stratified train/val/test split across both sentiment classes AND domains.
    Splits:
      - Training:   70%
      - Validation: 15%
      - Testing:    15%
    Stratification key: domain + "_" + sentiment.
    This guarantees zero data leakage and ensures identical representation
    of classes and domains across all three partitions.
    """
    print("\n==================================================")
    print("STEP 3: STRATIFIED DUAL-DOMAIN SPLITTING (70% / 15% / 15%)")
    print("==================================================")

    # Create joint stratification key
    strat_key = df["domain"].astype(str) + "_" + df["sentiment"].astype(str)

    # First split into train_val (85%) and unseen test (15%)
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=strat_key,
        random_state=random_state
    )

    # Val size relative to train_val: 0.15 / 0.85
    strat_key_tv = train_val_df["domain"].astype(str) + "_" + train_val_df["sentiment"].astype(str)
    adjusted_val_size = val_size / (1.0 - test_size)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val_size,
        stratify=strat_key_tv,
        random_state=random_state
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    total_samples = len(df)
    print(f"Total Combined Cleaned Samples: {total_samples}")
    print(f"Training split   (70%): {len(train_df)} samples ({len(train_df)/total_samples*100:.2f}%)")
    print(f"Validation split (15%): {len(val_df)} samples ({len(val_df)/total_samples*100:.2f}%)")
    print(f"Testing split    (15%): {len(test_df)} samples ({len(test_df)/total_samples*100:.2f}%)")

    print("\nTest Split Domain Verification:")
    print(f"  Financial test samples: {len(test_df[test_df['domain'] == 'financial'])}")
    print(f"  General test samples:   {len(test_df[test_df['domain'] == 'general'])}")
    print("The test split is completely isolated and strictly unseen during fine-tuning.")

    return train_df, val_df, test_df


if __name__ == "__main__":
    df = load_and_preprocess_data()
    train_df, val_df, test_df = split_data(df)
