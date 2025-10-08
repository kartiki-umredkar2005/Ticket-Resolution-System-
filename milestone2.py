import os
from pathlib import Path
import pandas as pd
from datetime import datetime

DEVICE = "cpu"
os.environ.setdefault("HF_HOME", r"D:\huggingface_cache")

TRAINING_DATA = "customer_support_tickets.csv"
USER_LOGS = "user_ticket_logs.csv"
FAISS_INDEX_DIR = "faiss_index"

# Placeholders only
_models = {"classifier": None, "embedder": None, "generator": None}
CATEGORIES = ["Connectivity","Billing","Hardware","Software","Account","General"]

# Lazy-load models inside function
def _load_models():
    if all(_models.values()):  # all three models loaded
        return
    try:
        from transformers import pipeline
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError("Install transformers and sentence-transformers")
    if _models["classifier"] is None:
        _models["classifier"] = pipeline("zero-shot-classification",
                                         model="facebook/bart-large-mnli",
                                         device=-1 if DEVICE=="cpu" else 0)
    if _models["generator"] is None:
        _models["generator"] = pipeline("text2text-generation",
                                        model=r"D:\huggingface_cache\flan-t5-base",
                                        device=-1 if DEVICE=="cpu" else 0)
    if _models["embedder"] is None:
        _models["embedder"] = SentenceTransformer("all-MiniLM-L6-v2")

# Categorization
def categorize_problem(problem: str) -> str:
    if not problem.strip(): return "General"
    _load_models()
    cls = _models["classifier"]
    res = cls(problem, CATEGORIES)
    if isinstance(res, dict) and "labels" in res:
        return res["labels"][0]
    if isinstance(res, list) and res and "labels" in res[0]:
        return res[0]["labels"][0]
    return "General"

# Minimal function-only code — no top-level pipeline calls
def init_agent():
    class Agent:
        def run(self, query: str):
            cat = categorize_problem(query)
            return {"category": cat, "solution": "dummy"}  # safe placeholder
    return Agent()
