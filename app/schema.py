from pydantic import BaseModel
from typing import List

class TrainResponse(BaseModel):
    n_samples: int
    n_features: int
    feature_names: List[str]
    n_trees: int
    sample_size: int
    message: str

class ScoredRow(BaseModel):
    row_index: int
    anomaly_score: float
    is_anomaly: bool

class ScoreResponse(BaseModel):
    n_rows_scored: int
    threshold_used: float
    scores: List[ScoredRow]
    top_outliers: List[ScoredRow]