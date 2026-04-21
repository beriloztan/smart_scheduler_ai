# 📅 AI-Based Smart Scheduler

An NLP-powered scheduling assistant that understands natural English and manages your daily calendar automatically.

> **NLP Assignment Project** — Intent Classification Track  
> Model: TF-IDF + Logistic Regression · Framework: Streamlit

---

## What It Does

You type a sentence in plain English. The system figures out what you mean, extracts the relevant details, and updates your schedule — no forms, no dropdowns.

```
"I need to study machine learning for 2 hours tomorrow at 10 AM"
  → Intent: add_task (94% confidence)
  → Scheduled: Tomorrow, 10:00–12:00 ✓

"Move my coding session to Friday"
  → Intent: reschedule_task (91% confidence)
  → Rescheduled: Friday, 09:00–10:00 ✓
```

---

## Features

- **Intent detection** — classifies 4 intents with confidence scores
- **Entity extraction** — pulls out day, time, duration, and task title via regex
- **Conflict detection** — automatically finds the next free slot when requested time is taken
- **Live schedule** — sidebar updates in real time throughout the session
- **Transparent AI** — every prediction shows its confidence score

### Supported Intents

| Intent | Example |
|---|---|
| `add_task` | "Schedule a meeting on Friday for 1 hour" |
| `show_schedule` | "What do I have planned today?" |
| `remove_task` | "Cancel my study session" |
| `reschedule_task` | "Move my workout to Saturday" |

---

## Tech Stack

| Layer | Technology |
|---|---|
| NLP Model | TF-IDF + Logistic Regression (scikit-learn) |
| Entity Extraction | Regex (day, time, duration, title) |
| Scheduler | In-memory engine, 09:00–23:00 working hours |
| Interface | Streamlit |
| Language | Python 3.10+ |

---

## Project Structure

```
smart_scheduler_ai/
├── app.py                    ← Streamlit application
├── requirements.txt
├── generate_report.py        ← PDF report generator
├── data/
│   └── intent_dataset.csv    ← 100 labelled examples (4 intents)
├── model/
│   ├── train_model.py        ← Training script
│   └── intent_model.pkl      ← Saved pipeline (generated after training)
├── nlp/
│   └── entity_extractor.py   ← Regex-based entity extraction
└── scheduler/
    └── engine.py             ← Conflict detection + slot finder
```

---

## Setup & Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Train the model** *(run once)*
```bash
python model/train_model.py
```

This prints accuracy, F1-score, and confusion matrix to the terminal.

**3. Launch the app**
```bash
streamlit run app.py
```

---

## Model Performance

Trained on a custom dataset of 100 hand-labelled sentences. Evaluated on a stratified 20% held-out test set (20 examples).

| Intent | Precision | Recall | F1-Score |
|---|---|---|---|
| add_task | 1.00 | 1.00 | 1.00 |
| show_schedule | 1.00 | 1.00 | 1.00 |
| remove_task | 1.00 | 1.00 | 1.00 |
| reschedule_task | 1.00 | 1.00 | 1.00 |
| **Overall Accuracy** | | | **1.00** |

> The perfect test-set score is expected for a small, hand-crafted dataset with four lexically distinct intent classes. Live inference confidence scores range between **65% – 95%**, reflecting genuine model uncertainty on unseen or unusually phrased inputs.

---

## Demo

📹 Video: [YouTube Link]  
📄 Report: `report.pdf` (generated via `python generate_report.py`)
