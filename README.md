## Problem Description

Telecommunications providers lose significant revenue when customers cancel their service (“churn”). Churn is often driven by factors like contract type, tenure, pricing, and service add-ons, but it’s hard to identify at-risk customers early using manual rules alone.

This project builds a **customer churn prediction service** using the [**Telco Customer Churn**](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset. Given a customer’s account and service attributes, the system outputs a **churn probability** and a **binary churn prediction** (churn / not churn).

### How the solution will be used

The model is intended to be used as a lightweight decision-support tool for retention workflows, such as:

* **Targeted retention campaigns:** prioritize outreach to customers with high churn probability.
* **Customer care routing:** flag high-risk customers for proactive support.
* **Business analysis:** understand which service and billing factors correlate with churn and guide policy/pricing changes.

### Output

For each input customer record, the API returns:

* `probabilities`: churn probability (0.0–1.0)
* `predictions`: final label using a configurable threshold (default 0.5)
* `threshold`: the cutoff used to convert probability → label
* `n`: number of records scored (supports single or batch inference)

Example response:

```json
{
  "predictions": [1],
  "probabilities": [0.7896752132343341],
  "threshold": 0.5,
  "n": 1
}
```

Interpretation: the model estimates ~79% churn risk; since this is above 0.5, it predicts churn (`1`).

---
## Prerequisites

You must have Docker on your system to build and run the container itself.

You can also run the Python scripts using 'uv'.


## Run with Docker

### 1) Build

```bash
docker build -t telco-churn:latest .
```

### 2) Run

```bash
docker run --rm -p 8000:8000 telco-churn:latest
```

Then open:

* `http://127.0.0.1:8000/`

### 3) Test inside Docker (from your host)

Use the  `Try it` button on the homepage or the following `curl` commands:

**macOS / Linux**

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" --data-binary "@payload.json"
```

**Windows PowerShell**

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" --data-binary "@payload.json"
```



---

## Run from Python Script

### 1) Setup (uv)

From the project root:

```bash
uv sync
```

This installs all dependencies into the project’s `.venv` based on `pyproject.toml` and `uv.lock`.

---



### 2) Start the API service

```bash
uv run serve.py
```

The service will start on:

* Homepage: `http://127.0.0.1:8000/`
* Swagger docs: `http://127.0.0.1:8000/docs`
* Health check: `http://127.0.0.1:8000/health`

---

### 3) Run a test prediction (using `payload.json`)

Use the  `Try it` button on the homepage or the following `curl` commands:

**macOS / Linux**

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" --data-binary "@payload.json"
```

**Windows PowerShell**

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" --data-binary "@payload.json"
```

## Exploratory Data Analysis (EDA)

The project includes an extensive EDA workflow to make the dataset quality and churn drivers clear before training:

* **Schema validation:** confirmed the dataset matches the standard 21-column Telco schema (plus engineered columns added later).
* **Data quality checks:** inspected missing values and value ranges across numeric and categorical fields. In particular, `TotalCharges` is commonly stored as text and may contain blanks; it is converted to numeric and missing values are handled consistently.
* **Target analysis:** examined churn distribution to understand class imbalance and guide metric choice (PR-AUC is tracked alongside ROC-AUC).
* **Baseline feature importance (EDA-level):** computed **permutation importance** using a simple logistic regression pipeline (with proper preprocessing: imputation + scaling + one-hot encoding). This provided an interpretable “first look” at which features matter most. Top drivers included **tenure**, **contract type**, and **internet service** (consistent with churn intuition).
* **Hypothesis-driven feature experiments:** based on EDA insights, we tested lightweight engineered features. A quick **ablation study** evaluated each engineered feature independently and compared validation ROC-AUC / PR-AUC. Only `YesAddonCount` (count of subscribed add-on services) provided a small PR-AUC improvement, so it was retained.

---

## Model Training

### Model choice

The final model is a **CatBoostClassifier** trained on the tabular churn dataset. CatBoost is well-suited for this problem because it:

* handles categorical features effectively,
* performs strongly on tabular data,
* supports GPU acceleration for fast experimentation.

### Training setup

* **Train/validation split:** stratified split to preserve churn rate.
* **Class imbalance handling:** `auto_class_weights="Balanced"`.
* **Early stopping:** enabled with a validation set to prevent overfitting and select the best iteration automatically.
* **Metrics:** ROC-AUC and PR-AUC are reported; PR-AUC is emphasized due to class imbalance.

### Tuning approach

Training quality was improved through **hyperparameter tuning** using Optuna:

* objective metric: **PR-AUC** (more informative for imbalanced churn)
* tuned parameters included: `depth`, `learning_rate`, `l2_leaf_reg`, `random_strength`, `border_count`, and bootstrap settings (GPU-safe).
* the final tuned model achieved approximately:

  * **Validation ROC-AUC:** ~0.847
  * **Validation PR-AUC:** ~0.673
  * with early stopping selecting the best iteration.

### Reproducibility

Training is fully reproducible via:

* `train.py` → trains and saves artifacts to `models/`
* `predict.py` → loads artifacts and performs consistent preprocessing + inference
* `serve.py` → exposes a FastAPI web service (`/predict`, `/docs`, homepage)

---





