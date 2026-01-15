from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Union

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from predict import predict as predict_fn

Payload = Union[Dict[str, Any], List[Dict[str, Any]]]

app = FastAPI(title="Telco Churn Predictor", version="1.0")

BASE_DIR = Path(__file__).resolve().parent

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(payload: Payload):
    try:
        return predict_fn(payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("serve:app", host=host, port=port, reload=False)
