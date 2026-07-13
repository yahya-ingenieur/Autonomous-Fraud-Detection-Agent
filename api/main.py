from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'fraud_model.joblib'
SCALER_PATH = BASE_DIR / 'models' / 'scaler.joblib'

# Exact column order the model was trained on (see notebooks/main.ipynb, Step A/C)
FEATURE_COLUMNS = [f'V{i}' for i in range(1, 29)] + ['scaled_amount', 'scaled_time']

model = joblib.load(MODEL_PATH)
scalers = joblib.load(SCALER_PATH)
amount_scaler = scalers['amount_scaler']
time_scaler = scalers['time_scaler']

app = FastAPI(title='Fraud Detection API')


class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict')
def predict(transaction: Transaction):
    data = transaction.model_dump()

    scaled_amount = amount_scaler.transform([[data['Amount']]])[0][0]
    scaled_time = time_scaler.transform([[data['Time']]])[0][0]

    row = {f'V{i}': data[f'V{i}'] for i in range(1, 29)}
    row['scaled_amount'] = scaled_amount
    row['scaled_time'] = scaled_time

    X = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    fraud_probability = float(model.predict_proba(X)[0][1])
    label = 'fraud' if fraud_probability >= 0.5 else 'legitimate'

    return {
        'fraud_probability': fraud_probability,
        'label': label,
        'threshold': 0.5,
    }


if __name__ == '__main__':
    import uvicorn

    uvicorn.run('main:app', host='0.0.0.0', port=8000, reload=True)
