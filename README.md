# Breast Cancer Classification — Educational Demo

> **Safety notice:** This project is strictly for machine-learning education. It is **not a medical diagnostic device**, is not clinically validated, and must not be used to make health decisions.

A Flask interface for a logistic regression classifier trained on scikit-learn's Breast Cancer Wisconsin (Diagnostic) dataset.

## Project overview
- **Dataset:** `sklearn.datasets.load_breast_cancer`
- **Task:** Binary classification (`0 = malignant`, `1 = benign` in the dataset)
- **Algorithm:** Logistic Regression (`max_iter=1000`)
- **Technologies:** Python, NumPy, pandas, scikit-learn, joblib, Flask
- **Saved artifacts:** `model/breast_cancer_model.pkl`, `model/scaler.pkl`

## Five measurements
The application accepts mean radius, mean texture, mean perimeter, mean area and mean concavity.

## Model development
`model/model_building.py` selects these five features, applies a stratified 80/20 split (`random_state=42`), learns a StandardScaler only from training data, and fits logistic regression. Its evaluation code prints accuracy, precision, recall, F1 and a classification report. Performance figures have not been independently verified.

## Run locally

```bash
git clone https://github.com/Dayomikun1/Breast-Cancer_Project.git
cd Breast-Cancer_Project
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Visit `http://127.0.0.1:5000/`. To retrain, run `python model_building.py` inside `model/` and retain both generated joblib files.

## Files
- `app.py` — prediction endpoint
- `templates/index.html` — web interface
- `model/model_building.py` — training code
- `model/breast_cancer_model.pkl` — classifier
- `model/scaler.pkl` — preprocessing

**Demo:** [Educational classification web app](https://breast-cancer-prediction-bzh6.onrender.com/) (URL noted in repository, not independently verified).

## Limitations
The model uses five selected features, lacks external clinical validation, and can produce incorrect labels. Do not submit patient data or interpret any result as a diagnosis. Medical questions require a qualified healthcare professional.
