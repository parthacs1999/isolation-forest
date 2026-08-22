import io
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.isolation_forest import IsolationForest
from app.model_store import save_model, load_model
from app.schema import TrainResponse, ScoredRow, ScoreResponse

app = FastAPI(
    title="Isolation forest anomaly detection",
    description="From-scratch implementation of Liu, Ting & Zhou (2008)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

def _read_numeric_csv(file_bytes: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] == 0:
        raise HTTPException(status_code=400, detail="No numeric columns found in the uploaded CSV.")
    if numeric_df.isnull().values.any():
        numeric_df = numeric_df.fillna(numeric_df.mean())
    return numeric_df

@app.get("/health")
def health_check():
    model = load_model()
    return {"status": "ok", "model_trained": model is not None}

@app.post("/train", response_model=TrainResponse)
async def train(file: UploadFile = File(...)):
    file_bytes = await file.read()
    df = _read_numeric_csv(file_bytes)
    X = df.values.astype(float)
    n_samples, n_features = X.shape
    if n_samples < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 rows to train a meaningful model.")
    sample_size = min(256, n_samples)
    forest = IsolationForest(n_trees=100, sample_size=sample_size, random_state=42)
    forest.fit(X)
    save_model(forest, feature_names=list(df.columns))
    return TrainResponse(
        n_samples=n_samples,
        n_features=n_features,
        feature_names=list(df.columns),
        n_trees=forest.n_trees,
        sample_size=forest.sample_size,
        message="Model trained and saved successfully.",
    )

@app.post("/score", response_model=ScoreResponse)
async def score(file: UploadFile = File(...), threshold: float = 0.6, top_n: int = 10):
    stored = load_model()
    if stored is None:
        raise HTTPException(status_code=400, detail="No trained model found. Call /train first.")

    forest = stored["forest"]
    feature_names = stored["feature_names"]
    file_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Uploaded CSV is missing columns the model was trained on: {missing}")

    X = df[feature_names].values.astype(float)
    scores = forest.anomaly_score(X)

    scored_rows = [
        ScoredRow(row_index=i, anomaly_score=round(float(s), 4), is_anomaly=bool(s > threshold))
        for i, s in enumerate(scores)
    ]
    top_outliers = sorted(scored_rows, key=lambda r: r.anomaly_score, reverse=True)[:top_n]
    return ScoreResponse(
        n_rows_scored=len(scored_rows),
        threshold_used=threshold,
        scores=scored_rows,
        top_outliers=top_outliers,
    )