# NIFTY Signal Pod — AI-SLM Intern Screening

A fine-tuned small language model that generates NIFTY 50 options trading signals,
wrapped in a safety orchestrator that enforces structured output and suppression rules.

## Kaggle Notebook
<!-- Add your Kaggle notebook URL here after your first training run -->
**Kaggle notebook URL:** `[ADD AFTER FIRST RUN]`

## Project Structure

```
nifty-signal-pod/
├── data_audit.py          # Step 1: inspect and clean training data
├── eval_suite.py          # Step 2: evaluation framework (committed before training)
├── orchestrator.py        # Safety wrapper with 3 suppression rules
├── notebooks/
│   └── kaggle_finetune.ipynb   # Fine-tuning + RAG experiment (run on Kaggle)
├── data/
│   ├── finetune_instructions.jsonl         # raw training data (do not use directly)
│   ├── finetune_instructions_clean.jsonl   # cleaned output of data_audit.py
│   ├── market_states.parquet               # 60 days of NIFTY market data
│   ├── rag_corpus.jsonl                    # 100 historical episodes for RAG
│   └── retrieve.py                         # provided retrieval function (do not modify)
├── logs/                  # orchestrator decision logs
├── mlruns/                # MLflow artifacts
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Run Order

### 1. Data Audit (local)
```bash
python data_audit.py
```
Outputs `data/finetune_instructions_clean.jsonl` and `data/audit_report.txt`.

### 2. Verify Eval Suite (local)
```bash
python eval_suite.py
```
Smoke test confirms thresholds and metrics are functional.

### 3. Verify Orchestrator (local)
```bash
python orchestrator.py
```
Tests all 5 rule paths (ADX suppression, parse failure, schema failure, low conviction, happy path).

### 4. Fine-tuning + Evaluation (Kaggle)
- Upload `data/finetune_instructions_clean.jsonl`, `data/market_states.parquet`,
  `data/rag_corpus.jsonl`, `data/retrieve.py`, `eval_suite.py`, `orchestrator.py`
  as a Kaggle Dataset.
- Open `notebooks/kaggle_finetune.ipynb` on Kaggle.
- Set accelerator to **GPU T4 x1**.
- Run all cells in order.

## Key Design Decisions

**Model: TinyLlama-1.1B-Chat-v1.0**
Chosen over Phi-2 (2.7B) for reliable fit on Kaggle T4 with headroom for LoRA adapters.
This task is structured output generation, not reasoning — smaller model is appropriate.

**LoRA rank=8**
Rank 8 is the midpoint of the allowed 4–16 range. Validated against ranks 4 and 16
in MLflow runs 1–3. See Section 3 of the report.

**Data cleaning**
45 of 300 training rows had `conviction` as strings (`"high"`, `"moderate"`, etc.).
Strategy: extract float from `"0.8 (high)"` format (6 rows recovered), drop the rest (39 rows).
Final training set: 261 examples. See `data/audit_report.txt`.

**Walk-forward evaluation only**
Days 31–60, evaluated in 6 windows of 5 days each.
k-fold on a time series leaks future data into past folds and is disqualifying per brief.

## LoRA Adapter Weights
<!-- Add download link after training -->
Adapter weights: `[ADD LINK]`
