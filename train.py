"""
BERT Model Training Module for Explainable Sentiment Analysis
Fine-tunes bert-base-uncased for 3-class sentiment classification using class-weighted
cross-entropy loss, linear warmup LR scheduler, gradient clipping, early stopping,
and validation Macro F1 model checkpoint selection.
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import load_and_preprocess_data, split_data, SentimentDataset, LABEL_MAP


def set_seed(seed=42):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def train_epoch(model, dataloader, optimizer, scheduler, criterion, device):
    """Trains the model for one epoch with class-weighted loss, gradient clipping, and LR scheduling."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(dataloader)

    print(f"\n  [TRAIN] Starting training pass across {num_batches} batches...", flush=True)

    for step, batch in enumerate(dataloader, 1):
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        loss = criterion(logits, labels)

        loss.backward()
        
        # Gradient Clipping (max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()

        b_size = input_ids.size(0)
        total_loss += loss.item() * b_size
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += b_size

        # Print progress every 20 batches and on the final batch
        if step % 20 == 0 or step == num_batches:
            current_loss = total_loss / total
            current_acc = (correct / total) * 100.0
            current_lr = scheduler.get_last_lr()[0]
            percent = (step / num_batches) * 100.0
            print(
                f"  Batch [{step:3d}/{num_batches:3d}] ({percent:5.1f}%) | "
                f"Running Loss: {current_loss:.4f} | Running Acc: {current_acc:5.2f}% | "
                f"LR: {current_lr:.2e}",
                flush=True
            )

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def eval_model(model, dataloader, criterion, device):
    """Evaluates the model on validation set with class-weighted loss and computes per-class F1."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    num_batches = len(dataloader)

    print(f"\n  [EVAL] Starting validation pass across {num_batches} batches...", flush=True)

    with torch.no_grad():
        for step, batch in enumerate(dataloader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            loss = criterion(logits, labels)

            total_loss += loss.item() * input_ids.size(0)
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

            if step % 20 == 0 or step == num_batches:
                percent = (step / num_batches) * 100.0
                print(f"  Val Batch [{step:3d}/{num_batches:3d}] ({percent:5.1f}%)", flush=True)

    total_samples = len(all_labels)
    avg_loss = total_loss / total_samples
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_per_class = f1_score(all_labels, all_preds, average=None, labels=[0, 1, 2])

    return avg_loss, accuracy, f1_macro, f1_per_class


def plot_training_curves(history, save_dir="results/training_curves"):
    """Plots and saves loss and accuracy curves."""
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    # 1. Training vs Validation Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], "b-o", label="Training Loss", linewidth=2)
    plt.plot(epochs, history["val_loss"], "r--s", label="Validation Loss", linewidth=2)
    plt.title("Training vs Validation Loss (Class-Weighted Cross Entropy)", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    loss_path = os.path.join(save_dir, "training_validation_loss.png")
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"Saved loss curve to: {loss_path}", flush=True)

    # 2. Training vs Validation Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], "b-o", label="Training Accuracy", linewidth=2)
    plt.plot(epochs, history["val_acc"], "g--s", label="Validation Accuracy", linewidth=2)
    plt.title("Training vs Validation Accuracy", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()
    acc_path = os.path.join(save_dir, "training_validation_accuracy.png")
    plt.savefig(acc_path, dpi=300)
    plt.close()
    print(f"Saved accuracy curve to: {acc_path}", flush=True)


def train_bert(
    model_name="bert-base-uncased",
    learning_rate=2e-5,
    batch_size=16,
    epochs=3,
    max_len=64,
    seed=42,
    max_samples=None,
    patience=1,
    model_save_dir="models/bert_sentiment_model"
):
    """
    Main fine-tuning function for BERT 3-class sentiment classifier.
    Features:
      - Class-Weighted Cross-Entropy Loss (computed ONLY on training set)
      - Linear warmup learning rate scheduler (10% warmup)
      - Gradient clipping (max_norm=1.0)
      - Early stopping based ONLY on Validation Macro F1
      - Save ONLY the best validation Macro F1 checkpoint
      - Completely untouched test set (15%)
    """
    print("==================================================", flush=True)
    print("STEP 4: SETUP & BERT INITIALIZATION", flush=True)
    print("==================================================", flush=True)
    set_seed(seed)

    # Automatically detect GPU vs CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Detected Hardware Device: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU Model: {torch.cuda.get_device_name(0)}", flush=True)

    # Load pre-processed dataset
    processed_csv = os.path.join("data", "processed", "processed_sentiment_data.csv")
    if os.path.exists(processed_csv):
        print(f"Loading pre-processed dual-domain dataset from: {processed_csv}", flush=True)
        df = pd.read_csv(processed_csv)
    else:
        df = load_and_preprocess_data()

    if max_samples is not None and len(df) > max_samples:
        print(f"\n[CONFIG NOTE] User configured max_samples={max_samples}. Sampling {max_samples} records...", flush=True)
        strat_key = df["domain"].astype(str) + "_" + df["sentiment"].astype(str)
        df = df.groupby(strat_key, group_keys=False).apply(
            lambda x: x.sample(int(np.rint(len(x) * max_samples / len(df))), random_state=seed)
        ).reset_index(drop=True)
    else:
        print(f"\nTraining on FULL cleaned dual-domain dataset: {len(df)} total records.", flush=True)

    # Stratified Train (70%) / Val (15%) / Test (15%) Split
    train_df, val_df, test_df = split_data(df, test_size=0.15, val_size=0.15, random_state=seed)

    # Calculate Class Weights strictly from Training Set ONLY
    print("\n--------------------------------------------------", flush=True)
    print("CALCULATING CLASS WEIGHTS (Training Set ONLY)", flush=True)
    print("--------------------------------------------------", flush=True)
    train_labels = train_df["sentiment"].values
    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2]),
        y=train_labels
    )
    class_weights_tensor = torch.tensor(class_weights_arr, dtype=torch.float).to(device)
    
    print(f"  Negative (0): {class_weights_arr[0]:.4f}", flush=True)
    print(f"  Neutral  (1): {class_weights_arr[1]:.4f}", flush=True)
    print(f"  Positive (2): {class_weights_arr[2]:.4f}", flush=True)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    # BERT Tokenizer
    print(f"\nLoading BERT Tokenizer ({model_name})...", flush=True)
    tokenizer = BertTokenizerFast.from_pretrained(model_name)

    # PyTorch Datasets & DataLoaders
    train_dataset = SentimentDataset(train_df["text"].values, train_df["sentiment"].values, tokenizer, max_len=max_len)
    val_dataset = SentimentDataset(val_df["text"].values, val_df["sentiment"].values, tokenizer, max_len=max_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Pretrained BERT Classifier
    print(f"Loading Pretrained BERT Model ({model_name}) with num_labels=3...", flush=True)
    model = BertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3
    )
    model.to(device)

    # Optimizer & Linear Warmup Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_training_steps = len(train_loader) * epochs
    num_warmup_steps = int(0.10 * total_training_steps)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=total_training_steps
    )

    print("\n==================================================", flush=True)
    print("STEP 5: FINE-TUNING BERT MODEL", flush=True)
    print("==================================================", flush=True)
    print(
        f"Hyperparameters: LR={learning_rate}, Batch Size={batch_size}, Max Epochs={epochs}, "
        f"Max Len={max_len}, Warmup Steps={num_warmup_steps}/{total_training_steps}, Seed={seed}\n",

        flush=True
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "val_f1_neg": [],
        "val_f1_neu": [],
        "val_f1_pos": []
    }

    best_val_f1 = -1.0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        print(f"\n--------------------------------------------------", flush=True)
        print(f">>> STARTING EPOCH [{epoch}/{epochs}] <<<", flush=True)
        print(f"--------------------------------------------------", flush=True)

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        val_loss, val_acc, val_f1, f1_per_class = eval_model(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["val_f1_neg"].append(f1_per_class[0])
        history["val_f1_neu"].append(f1_per_class[1])
        history["val_f1_pos"].append(f1_per_class[2])

        print(f"\n--------------------------------------------------", flush=True)
        print(f"EPOCH [{epoch}/{epochs}] SUMMARY RESULTS:", flush=True)
        print(f"  Training Loss:       {train_loss:.4f}", flush=True)
        print(f"  Training Accuracy:   {train_acc*100:.2f}%", flush=True)
        print(f"  Validation Loss:     {val_loss:.4f}", flush=True)
        print(f"  Validation Accuracy: {val_acc*100:.2f}%", flush=True)
        print(f"  Validation Macro F1: {val_f1:.4f}", flush=True)
        print(f"  Per-Class Validation F1 Scores:", flush=True)
        print(f"    - Negative (0): {f1_per_class[0]:.4f}", flush=True)
        print(f"    - Neutral  (1): {f1_per_class[1]:.4f}", flush=True)
        print(f"    - Positive (2): {f1_per_class[2]:.4f}", flush=True)

        # Early stopping & model selection based strictly on validation Macro F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            os.makedirs(model_save_dir, exist_ok=True)
            model.save_pretrained(model_save_dir)
            tokenizer.save_pretrained(model_save_dir)
            print(f"  --> [BEST MODEL] Saved new best checkpoint to '{model_save_dir}' (Val Macro F1: {val_f1:.4f})", flush=True)
        else:
            patience_counter += 1
            print(f"  --> [NO IMPROVEMENT] Val Macro F1 did not improve. Early stopping counter: {patience_counter}/{patience}", flush=True)
            if patience_counter >= patience:
                print(f"\n[EARLY STOPPING] Validation Macro F1 did not improve for {patience} epoch(s). Stopping training early.", flush=True)
                break

        print(f"--------------------------------------------------", flush=True)

    print("\nBERT fine-tuning completed successfully!", flush=True)
    plot_training_curves(history)

    # Automatically evaluate dual-domain performance on unseen test set
    try:
        from evaluate import evaluate_test_set
        print("\n" + "="*50, flush=True)
        print("RUNNING AUTOMATIC POST-TRAINING TEST EVALUATION", flush=True)
        print("="*50, flush=True)
        evaluate_test_set(model_dir=model_save_dir, test_df=test_df)
    except Exception as eval_err:
        print(f"Post-training evaluation notice: {eval_err}", flush=True)

    return model, tokenizer, history, test_df


if __name__ == "__main__":
    train_bert()
