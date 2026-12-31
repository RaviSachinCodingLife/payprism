"""FastAPI backend: scoring, live WebSocket feed, drift check and Gemini case notes."""
import json, os
import joblib, numpy as np, pandas as pd, requests
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from train import FEATURES, pca_error

M = joblib.load("artifacts/model.joblib")
STREAM = pd.read_csv("artifacts/stream.csv")
app = FastAPI(title="PayPrism API")

def score(df):
    X = M["imp"].transform(df[FEATURES])
    risk = M["rf"].predict_proba(X)[:, 1]
    comp = M["pca"].transform(X)
    nn = M["nn"].predict_proba(comp)[:, 1]
    odd = pca_error(M["pca"], X)
    # Reason for each feature: how much the risk changes if it is replaced by its typical (median) value
    effect = np.zeros_like(X)
    for j, typical in enumerate(M["imp"].statistics_):
        Xm = X.copy()
        Xm[:, j] = typical
        effect[:, j] = risk - M["rf"].predict_proba(Xm)[:, 1]
    out = []
    for i, row in enumerate(df[FEATURES].to_dict("records")):
        top = np.argsort(-np.abs(effect[i]))[:5]
        clean = {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}
        out.append({**clean, "risk": float(risk[i]), "nn_risk": float(nn[i]), "pc1": float(comp[i, 0]), "pc2": float(comp[i, 1]), "alert": bool(risk[i] >= M["threshold"]),
                    "unusual": bool(odd[i] > M["odd_cut"]),
                    "reasons": {FEATURES[j]: float(effect[i, j]) for j in top}})
    return out

class Txn(BaseModel):
    TransactionAmt: float
    hour: int
    card1: float | None = None
    card2: float | None = None
    addr1: float | None = None
    dist1: float | None = None
    C1: float | None = None
    C2: float | None = None
    C13: float | None = None
    C14: float | None = None
    D1: float | None = None
    D15: float | None = None

@app.post("/score")
def score_one(t: Txn):
    return score(pd.DataFrame([t.model_dump()], dtype=float))[0]

@app.post("/batch")
def batch(rows: list[Txn]):
    return score(pd.DataFrame([r.model_dump() for r in rows], columns=FEATURES, dtype=float))

@app.get("/metrics")
def metrics():
    return json.load(open("artifacts/metrics.json"))

@app.websocket("/ws")
async def feed(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            q = await ws.receive_json()
            start, n = int(q["start"]) % len(STREAM), min(int(q["n"]), 100)
            rows = score(STREAM.iloc[start:start + n])
            for k, r in enumerate(rows):
                r["id"] = f"TX{start + k:06d}"
            await ws.send_json(rows)
    except WebSocketDisconnect:
        pass

def psi(ref, new):
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, 11)))[1:-1]
    share = lambda v: np.bincount(np.searchsorted(edges, v[~np.isnan(v)]), minlength=len(edges) + 1) / max((~np.isnan(v)).sum(), 1) + 1e-4
    a, b = share(ref), share(new)
    return float(((b - a) * np.log(b / a)).sum())

@app.post("/drift")
def drift(rows: list[Txn]):
    new = pd.DataFrame([r.model_dump() for r in rows], columns=FEATURES, dtype=float)
    return {f: psi(M["reference"][f].to_numpy(float), new[f].to_numpy(float)) for f in FEATURES}

@app.post("/case-note")
def case_note(t: dict):
    reasons = ", ".join(f"{k} {'raised' if v > 0 else 'lowered'} risk" for k, v in t["reasons"].items())
    fallback = (f"Risk {t['risk']:.0%} on a payment of {t['TransactionAmt']:.2f} at hour {int(t['hour'])}. "
                f"Main factors: {reasons}. Next step: verify with the cardholder before approving.")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return {"note": fallback, "source": "template"}
    prompt = ("Write a fraud case note in under 90 words for a human reviewer. Use only these facts, "
              "do not declare guilt, end with one next step. " + fallback)
    try:
        model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                          headers={"x-goog-api-key": key},
                          json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=30)
        r.raise_for_status()
        return {"note": r.json()["candidates"][0]["content"]["parts"][0]["text"], "source": "Gemini"}
    except Exception:
        return {"note": fallback, "source": "template (Gemini unavailable)"}
