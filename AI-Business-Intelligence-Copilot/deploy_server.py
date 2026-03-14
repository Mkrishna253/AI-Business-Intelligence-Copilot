import os
from threading import Lock
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query

from ai_copilot import answer_question
from data_pipeline import load_data
from feature_engineering import feature_engineering
from train_model import train_model


app = FastAPI(title="AI Business Intelligence Copilot API", version="1.0.0")

STATE = {
    "df": None,
    "model": None,
    "source_file": None,
    "source_mtime": None,
}
MODEL_LOCK = Lock()


def _active_source_file() -> str:
    return "sales_clean.csv" if Path("sales_clean.csv").exists() else "data.csv"


def _source_mtime(path: str) -> float | None:
    p = Path(path)
    if not p.exists():
        return None
    return p.stat().st_mtime


def ensure_model_loaded():
    source_file = _active_source_file()
    source_mtime = _source_mtime(source_file)

    cache_valid = (
        STATE["df"] is not None
        and STATE["model"] is not None
        and STATE["source_file"] == source_file
        and STATE["source_mtime"] == source_mtime
    )

    if cache_valid:
        return STATE["df"], STATE["model"]

    with MODEL_LOCK:
        source_file = _active_source_file()
        source_mtime = _source_mtime(source_file)
        cache_valid = (
            STATE["df"] is not None
            and STATE["model"] is not None
            and STATE["source_file"] == source_file
            and STATE["source_mtime"] == source_mtime
        )
        if cache_valid:
            return STATE["df"], STATE["model"]

        df = load_data(source_file)
        X, y = feature_engineering(
            df,
            target_col="revenue",
            drop_leakage=True,
            corr_threshold=0.9,
        )
        model = train_model(X, y)

        STATE["df"] = df
        STATE["model"] = model
        STATE["source_file"] = source_file
        STATE["source_mtime"] = source_mtime

    return df, model


@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "ai-business-intelligence-copilot",
        "message": "Use /ask?q=<question> to query the copilot",
    }


@app.get("/debug/counts")
def debug_counts():
    df, _ = ensure_model_loaded()
    payload = {
        "row_count": int(len(df)),
        "duplicates": int(df.duplicated().sum()),
        "source_file": STATE.get("source_file"),
    }

    if "region" in df.columns:
        payload["rows_by_region"] = {
            str(k): int(v) for k, v in df.groupby("region").size().to_dict().items()
        }

    return payload


@app.post("/reload")
def reload_state():
    with MODEL_LOCK:
        STATE["df"] = None
        STATE["model"] = None
        STATE["source_file"] = None
        STATE["source_mtime"] = None

    df, _ = ensure_model_loaded()
    return {
        "status": "reloaded",
        "row_count": int(len(df)),
        "source_file": STATE.get("source_file"),
    }


@app.get("/reload")
def reload_state_get():
    return reload_state()


@app.get("/ask")
def ask(question: str = Query(..., alias="q")):
    prompt = question.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Missing query parameter q")

    try:
        df, model = ensure_model_loaded()
        answer = answer_question(prompt, df, model)
        return {"question": prompt, "answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("deploy_server:app", host="0.0.0.0", port=port, log_level="info")
