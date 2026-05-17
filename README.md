# SafeInference Collective

**Contract-Based Runtime Verification Framework for Reliable ML Inference Pipelines**

JECRC University, Jaipur | B.Tech AIML | 2025–26

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle and place it in `training/`.

### 3. Train the model
```bash
python training/train_model.py
```
This creates:
- `app/models/classifier.pkl`
- `app/drift/baseline_stats.json`

### 4. Start the API
```bash
uvicorn app.main:app --reload
```
API runs at: http://127.0.0.1:8000

### 5. Start the dashboard (separate terminal)
```bash
streamlit run dashboard/app.py
```
Dashboard runs at: http://localhost:8501

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Run inference with contract validation |
| GET | `/health` | System health score |
| GET | `/stats` | Aggregate statistics |
| GET | `/drift` | Recent drift events |

### Example prediction request
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 24,
    "MonthlyCharges": 55.5,
    "TotalCharges": 1200.0,
    "Contract": 0,
    "InternetService": 1,
    "PaymentMethod": 2
  }'
```

### Example response
```json
{
  "prediction": 0,
  "confidence": 0.87,
  "confidence_level": "HIGH",
  "warning": null,
  "drift_detected": false,
  "drift_details": []
}
```

---

## Running Tests
```bash
pytest tests/ -v
```

---

## Demo — Drift Simulation
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 0,
    "MonthlyCharges": 199.0,
    "TotalCharges": 199.0,
    "Contract": 0,
    "InternetService": 1,
    "PaymentMethod": 2
  }'
```
This triggers drift detection alerts visible on the dashboard.

---

## Demo — Contract Failure
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 99, "MonthlyCharges": 55.5, "TotalCharges": 1200.0, "Contract": 0, "InternetService": 1, "PaymentMethod": 2}'
```
Returns HTTP 422 with `INVALID_SCHEMA` error.

---

## Architecture

```
Request → Contract Validation → Model Inference → Confidence Guard → Drift Detection → DB Write → Response
                ↓                                        ↓                  ↓
         HTTP 422 on fail                        UNCERTAIN if LOW     drift_details populated
```

Four verification layers:
1. **Contract Validation** — Pydantic schema enforcement
2. **Confidence Guard** — HIGH / MEDIUM / LOW classification
3. **Drift Detection** — Mean shift, KL divergence, KS test
4. **Health Monitor** — Background daemon, 30s polling, health score
