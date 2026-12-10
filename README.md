# Heart Disease Prediction System

A beginner-friendly machine learning project that uses patient health measurements to estimate whether heart disease is detected by a classification model. It includes a Streamlit web form and a Random Forest model trained from the supplied `heart.csv` dataset.

> **Disclaimer:** This project is for learning and demonstration only. Its predictions are not a medical diagnosis and should not guide treatment decisions. Consult a qualified healthcare professional for medical advice.

## What this project uses

- **Python** for the application and model training
- **pandas** to read and prepare the CSV data
- **scikit-learn** to split the data, train a Random Forest classifier, and calculate test accuracy
- **joblib** to save and load the trained model
- **Streamlit** to provide the web interface

The app accepts age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, oldpeak, and ST slope. The dataset also includes `ca` and `thal`; the current simple form supplies fixed values for those two features.

## Project structure

```text
Heart-Disease-Prediction-System/
├── .gitignore          # Excludes the virtual environment and generated Python files
├── app.py              # Streamlit user interface and prediction logic
├── heart.csv           # Dataset used for training
├── heart_model.pkl     # Trained Random Forest model
├── README.md           # Project overview and instructions
├── requirements.txt    # Python package dependencies
├── train_model.py      # Loads data, trains/evaluates, and saves the model
└── .venv/              # Local virtual environment (create with setup steps; not committed)
```

## Setup and run (Windows PowerShell)

Open a terminal in this project folder. Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Train or retrain the model:

```powershell
python train_model.py
```

The script reports accuracy on a held-out test split and writes `heart_model.pkl` in this folder. Start the web app:

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal. If the default port is already in use, choose another one:

```powershell
streamlit run app.py --server.port 8502
```

### macOS or Linux

Use these activation and run commands instead:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Git commands

The `.venv/` directory is ignored by Git. To stage, commit, and push the project files:

```powershell
git add .gitignore README.md app.py heart.csv heart_model.pkl requirements.txt train_model.py
git status
git commit -m "Add heart disease prediction app"
git push -u origin main
```
