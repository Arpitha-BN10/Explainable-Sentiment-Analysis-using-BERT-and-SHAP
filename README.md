# EXPLAINABLE SENTIMENT ANALYSIS USING BERT AND SHAP

A complete academic machine learning model and experimental pipeline demonstrating fine-tuned BERT 3-class contextual sentiment analysis integrated with SHAP (SHapley Additive exPlanations) for token-level explainability.

---

## 📌 Project Objectives & Model Concept

- **BERT answers:** *"WHAT is the sentiment?"* (Negative / Neutral / Positive)
- **SHAP answers:** *"WHY did BERT predict this sentiment?"* (Token/Word contributions)

---

## 🏗️ End-to-End System Pipeline Workflow

```text
                SENTIMENT DATASET
                       ↓
                DATA CLEANING
                       ↓
         TRAIN(70%) / VAL(15%) / TEST(15%)
                       ↓
                BERT TOKENIZATION
                       ↓
              PRETRAINED BERT
                       ↓
                 FINE-TUNING
                       ↓
             SENTIMENT CLASSIFIER
                       ↓
              TEST SET EVALUATION
                       ↓
              TRAINED BERT MODEL
                       ↓
                 NEW TEXT
                       ↓
              SENTIMENT PREDICTION
                       ↓
             0: NEG / 1: NEU / 2: POS
                       ↓
                    SHAP
                       ↓
             WORD/TOKEN CONTRIBUTION
                       ↓
              EXPLAINABLE PREDICTION
```

---

## 📊 Dataset Specification & Class Distribution

The project uses the publicly available `zeroshot/twitter-financial-news-sentiment` English sentiment dataset (loaded from Hugging Face with fallback direct download).

- **Total Raw Records:** 11,931
- **Cleaned Records (after removing nulls, invalid text & duplicates):** 11,924

### Numerical Label Encodings:
| Label ID | Sentiment Class | Record Count | Percentage |
| :---: | :--- | :---: | :---: |
| `0` | **Negative** | 1,789 | 15.00% |
| `1` | **Neutral** | 7,738 | 64.89% |
| `2` | **Positive** | 2,397 | 20.10% |

### Stratified Data Partitioning (70% / 15% / 15%):
- **Training Set (70%):** 8,346 samples (used strictly for model fine-tuning)
- **Validation Set (15%):** 1,789 samples (used strictly for model selection via Val F1)
- **Testing Set (15%):** 1,789 samples (**completely unseen** during fine-tuning)

---

## 🤖 BERT Model Configuration

- **Model Architecture:** `bert-base-uncased` (`BertForSequenceClassification`, `num_labels=3`)
- **Optimizer:** PyTorch `AdamW` (learning rate: `2e-5`, weight decay: `0.01`)
- **Loss Function:** Cross-Entropy Loss
- **Tokenizer:** `BertTokenizerFast` (max sequence length: 128, special tokens `[CLS]`, `[SEP]`, truncation, padding, attention masks)
- **Hardware:** Automatic CUDA GPU detection with fallback to CPU

---

## 📁 Project Directory Layout

```text
Explainable_Sentiment_Analysis/
│
├── data/
│   ├── raw/                       # Raw downloaded datasets
│   └── processed/                 # Cleaned dataset (processed_sentiment_data.csv)
│
├── models/
│   └── bert_sentiment_model/      # Fine-tuned BERT checkpoint & tokenizer
│
├── notebooks/
│   └── explainable_sentiment_analysis.ipynb  # Complete 21-step academic notebook
│
├── src/
│   ├── data_preprocessing.py      # Real dataset loading, cleaning, & 70/15/15 split
│   ├── train.py                   # BERT fine-tuning loop & history curves
│   ├── evaluate.py                # Unseen test set (15%) performance evaluation
│   ├── predict.py                 # Sentiment inference & confidence calculation
│   └── explain.py                 # SHAP explainer integration & visual plot generator
│
├── results/
│   ├── training_curves/           # Training vs validation loss & accuracy plots
│   ├── confusion_matrix/          # Test set confusion matrix heatmap
│   └── shap/                      # Token-level SHAP contribution plots
│
├── requirements.txt               # Dependency requirements
└── README.md                      # Academic documentation
```

---

## ⚡ Execution Instructions

### 1. Preprocessing & Data Verification
```bash
python src/data_preprocessing.py
```

### 2. Train / Fine-Tune BERT Model
```bash
python src/train.py
```

### 3. Evaluate on Unseen Test Set
```bash
python src/evaluate.py
```

### 4. Make Sentiment Predictions
```bash
python src/predict.py
```

### 5. Generate SHAP Explanations
```bash
python src/explain.py
```

### 6. Interactive Notebook Demonstration
Run `notebooks/explainable_sentiment_analysis.ipynb` for step-by-step interactive execution.
