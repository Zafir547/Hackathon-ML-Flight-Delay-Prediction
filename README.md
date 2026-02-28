# ✈️ FlightIQ — Flight Delay Prediction

## 📁 Project Structure

```
flight_delay_prediction/
│
├── 📓 notebooks/
│   └── flight_delay_prediction.ipynb   ← ETL + Train + Test (RUN THIS FIRST)
│
├── 🔧 api/
│   └── main.py                         ← FastAPI backend
│
├── 🎨 frontend/
│   └── index.html                      ← Dashboard UI
│
├── 💾 models_saved/                    ← Auto-filled after notebook run
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_cols.pkl
│   └── model_info.json
│
├── 🧪 tests/
│   └── test_api.py                     ← API unit tests
│
├── .github/workflows/
│   └── deploy.yml                      ← GitHub Actions CI/CD
│
├── Dockerfile
└── requirements.txt
```

---

## 🚀 Step-by-Step: Kaise Chalayein

### Step 1 — Install
```bash
pip install -r requirements.txt
```

### Step 2 — Jupyter Notebook (ETL + Train + Test)
```bash
jupyter notebook notebooks/flight_delay_prediction.ipynb
```
- "Run All" karo
- Models `models_saved/` mein save ho jayenge
- MLflow tracking `mlflow.db` mein store hoga

### Step 3 — MLflow UI (Optional - model comparison dekhne ke liye)
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# → http://localhost:5000
```

### Step 4 — FastAPI Backend
```bash
uvicorn api.main:app --reload
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

### Step 5 — Frontend
```bash
# Seedha browser mein open karo:
open frontend/index.html
# Ya VS Code Live Server use karo
```

### Step 6 — Tests
```bash
pytest tests/ -v
```

### Step 7 — Docker
```bash
docker build -t flight-delay-api .
docker run -p 8000:8000 -v $(pwd)/models_saved:/app/models_saved flight-delay-api
```

---

## 🔄 Workflow Summary

```
[Notebook]          [Backend]         [Frontend]
ETL Pipeline   →   FastAPI API   →   index.html
Model Training     /predict          Dashboard UI
MLflow Tracking    /health           Live predictions
Unit Tests         /inference-logs   Inference log
Save Models →      ↑
models_saved/  ────┘
```

---

## ☁️ AWS Deploy (Free Tier)

1. ECR mein Docker image push karo
2. EC2 t2.micro launch karo
3. Docker container run karo
4. GitHub Actions se auto-deploy

See `.github/workflows/deploy.yml` for details.
