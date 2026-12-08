# Hybrid HMM + RNN Credit Card Fraud Detection System

An end-to-end machine learning and web application system for detecting fraudulent credit card transactions. To reduce false positivesâ€”a critical challenge in imbalanced fraud datasetsâ€”the system pairs a **statistical sequence model (Gaussian Hidden Markov Model)** with a **deep sequence classifier (TensorFlow Keras SimpleRNN)** using a consensus voting mechanism, surfaced through a **Flask** monitoring dashboard.

---

## How It Was Built & Architecture

1. **Data Preprocessing (`models/data_preprocessing.py`)**
   - Ingests raw transaction CSV datasets from `data/raw/`, concatenates records, separates features/labels, standardizes numerical features with `scikit-learn`'s `StandardScaler`, and splits into training and evaluation sets.
2. **Statistical Modeling â€” Gaussian HMM (`models/hmm_model.py`)**
   - Uses `hmmlearn.hmm.GaussianHMM` (`n_components=2`, full covariance) to model latent transaction states (`non-fraud` vs. `fraud`) and persists the trained artifact (`models/hmm_model.pkl`).
3. **Deep Sequence Modeling â€” Stacked SimpleRNN (`models/rnn_model.py`)**
   - Reshapes transaction sequences into 3D tensors `(samples, timesteps, features)` and trains a `tf.keras.Sequential` network (`SimpleRNN(64, return_sequences=True)` -> `SimpleRNN(32)` -> `Dense(1, activation="sigmoid")`) with Adam and binary cross-entropy loss, saving weights to `models/rnn_model.h5`.
4. **Consensus Voting & Evaluation (`models/accuracy_testing.py`)**
   - Evaluates transactions independently across both models and applies an **agreement voting rule**: a transaction is flagged as fraudulent only when **both** the HMM and RNN predict fraud, balancing statistical anomaly detection with learned non-linear sequence patterns.
5. **Batch Inference & Flask Dashboard (`models/flag_transactions.py`, `interface/dashboard.py`)**
   - Runs batch inference on processed data, serializes flagged records (`flagged_transactions.pkl`), and serves an authenticated Flask web UI (`login.html`, `dashboard.html`, `upload.html`) for uploading raw transaction CSVs, configuring alert thresholds, and reviewing flagged cases.

---

## Frameworks & Tech Stack

- **Machine Learning & Deep Learning:** TensorFlow / Keras, `hmmlearn`, Scikit-learn
- **Data Processing:** Pandas, NumPy, Pickle
- **Web Interface:** Flask, HTML5, CSS3, Werkzeug

---

## Project Structure

```text
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ data_preprocessing.py   # CSV ingestion, StandardScaler normalization & train/test split
â”‚   â”œâ”€â”€ hmm_model.py            # 2-state Gaussian HMM training & prediction
â”‚   â”œâ”€â”€ rnn_model.py            # Stacked Keras SimpleRNN training & prediction
â”‚   â”œâ”€â”€ accuracy_testing.py     # Dual-model consensus voting & evaluation
â”‚   â””â”€â”€ flag_transactions.py    # Batch inference & serialization for UI consumption
â”œâ”€â”€ interface/
â”‚   â”œâ”€â”€ dashboard.py            # Flask server, session auth, CSV upload & alert threshold routes
â”‚   â”œâ”€â”€ login.html / dashboard.html / upload.html / index.html / styles.css
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/                    # Raw CSV transaction inputs
â”‚   â””â”€â”€ processed/              # Preprocessed feature matrices
â””â”€â”€ Reports_proposals/          # Project proposals, technical architecture notes & reports
```

---

## Running Locally

```bash
# 1. Install core dependencies
pip install numpy pandas scikit-learn tensorflow hmmlearn flask werkzeug

# 2. Place raw transaction CSV dataset(s) under data/raw/
# 3. Train models and evaluate combined consensus accuracy
python models/accuracy_testing.py

# 4. Flag transactions and launch the Flask dashboard
python models/flag_transactions.py
python interface/dashboard.py
```