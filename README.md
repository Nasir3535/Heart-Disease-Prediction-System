# Heart Disease Prediction System

A small educational project that trains a Random Forest classifier from `heart.csv` and provides predictions through a Streamlit form.

## Setup and run

Open a terminal in this project folder, then run:

```bash
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `source .venv/bin/activate` instead. Install dependencies and train the model:

```bash
python -m pip install -r requirements.txt
python train_model.py
```

Training prints the accuracy on a held-out test split and saves `heart_model.pkl` in this folder. Start the app with:

```bash
streamlit run app.py
```

The form includes the requested patient fields. The dataset also contains `ca` and `thal`, so this simple interface uses fixed values for those two additional model features.

## Important

This project is for learning and demonstration only. Predictions are not a medical diagnosis and should not guide treatment decisions. Consult a qualified healthcare professional for medical advice.
