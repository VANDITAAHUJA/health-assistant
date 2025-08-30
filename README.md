# Healthcare Assistant (Demo Project)

> **Educational only — NOT for clinical use.**

This project trains a simple ML model to predict a *likely* disease from symptoms and vitals, then serves a small Streamlit app to try it out.

## Project structure

```
healthcare_assistant_project/
├── app/
│   └── app.py                # Streamlit interface
├── data/
│   └── sample_patients.csv   # Tiny toy dataset (replace with your real data)
├── model/
│   └── (generated)           # Trained model & metadata will be saved here
├── src/
│   └── train.py              # Training script (builds a pipeline + RandomForest)
├── requirements.txt
└── README.md
```

## Quick start

1. **Create & activate a virtual environment (recommended)**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Train the model**

```bash
python src/train.py
```

This will save the pipeline to `model/disease_model.joblib` and metadata to `model/metadata.json`.

4. **Run the app**

```bash
streamlit run app/app.py
```

Open the shown local URL in your browser.

## Using your own dataset

- Keep a similar format: one row per patient, columns for **demographics**, **vitals** (numeric), **binary symptom flags**, and a **target** column called `disease`.
- Update the file path in `src/train.py` if you rename the dataset file.
- The preprocessing pipeline automatically one-hot encodes `gender`, scales numeric features, and passes 0/1 symptom columns through.

## Ideas to improve

- Add more symptoms and real clinical features (e.g., SpO₂, diastolic BP, chronic conditions).
- Try different models: Logistic Regression, XGBoost/LightGBM, CalibratedClassifier for better probabilities.
- Use cross-validation & hyperparameter tuning (GridSearchCV/RandomizedSearchCV).
- Evaluate with F1, AUROC, and confusion matrices per class.
- Add a `top_k` explanation (e.g., SHAP) and a simple text report with first-aid advice.
- Internationalize the UI and add Hindi labels.
- Convert to a REST API with FastAPI and front-end with React (or keep Streamlit).

## Safety notice

This software is for **learning** only. It does **not** diagnose or treat any condition. Always consult qualified clinicians for medical advice.
