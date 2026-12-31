"""Train the PayPrism models. Uses IEEE-CIS if data/train_transaction.csv exists, else synthetic demo data."""
import json, os
import joblib, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import powerbi_kit

FEATURES = ["TransactionAmt", "hour", "card1", "card2", "addr1", "dist1", "C1", "C2", "C13", "C14", "D1", "D15"]
REVIEW_COST = 5.0  # assumed cost of manually reviewing one false alarm

def synthetic(n=60000, seed=7):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "TransactionDT": np.sort(r.integers(0, 90 * 86400, n)),
        "TransactionAmt": r.lognormal(4, 1, n).round(2),
        "card1": r.integers(1000, 18000, n), "card2": r.integers(100, 600, n),
        "addr1": r.integers(100, 540, n), "dist1": r.exponential(40, n),
        "C1": r.poisson(2, n), "C2": r.poisson(2, n), "C13": r.poisson(12, n),
        "C14": r.poisson(3, n), "D1": r.exponential(90, n), "D15": r.exponential(150, n)})
    night = ((d.TransactionDT // 3600) % 24) < 5
    z = (-6.5 + 2.5 * night + 2.5 * (d.TransactionAmt > 200) + 1.2 * (d.C1 > 3)
         + 2.2 * (d.D1 < 15) + 1.8 * (d.dist1 > 100))
    d["isFraud"] = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return d

def load():
    path = "data/train_transaction.csv"
    real = os.path.exists(path)
    if real:
        cols = ["isFraud", "TransactionDT"] + [f for f in FEATURES if f != "hour"]
        d = pd.read_csv(path, usecols=cols)
    else:
        d = synthetic()
    d["hour"] = (d.TransactionDT // 3600) % 24
    return d.sort_values("TransactionDT").reset_index(drop=True), real

def cost(y, p, amt, t):
    flag = p >= t
    return float(amt[(~flag) & (y == 1)].sum() + REVIEW_COST * (flag & (y == 0)).sum())

def pca_error(pca, X):
    """How badly PCA rebuilds a payment: a high error means an unusual pattern."""
    Z = pca[0].transform(X)
    return ((Z - pca[1].inverse_transform(pca[1].transform(Z))) ** 2).mean(axis=1)

def main():
    d, real = load()
    a, b = int(len(d) * .6), int(len(d) * .8)  # time split: train, validation, test
    tr, va, te = d[:a], d[a:b], d[b:]
    imp = SimpleImputer(strategy="median").fit(tr[FEATURES])
    X, V, T = (imp.transform(s[FEATURES]) for s in (tr, va, te))

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, tr.isFraud)
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=20,
                                n_jobs=-1, random_state=7).fit(X, tr.isFraud)
    pca = make_pipeline(StandardScaler(), PCA(n_components=8, random_state=7)).fit(X)
    nn = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=512,
                       max_iter=60, random_state=7).fit(pca.transform(X), tr.isFraud)

    pv = rf.predict_proba(V)[:, 1]
    grid = np.unique(np.quantile(pv, np.linspace(.5, .999, 200)))
    t = float(min(grid, key=lambda g: cost(va.isFraud.values, pv, va.TransactionAmt.values, g)))

    pt = rf.predict_proba(T)[:, 1]
    y, amt = te.isFraud.values, te.TransactionAmt.values
    m = {"data": "IEEE-CIS" if real else "synthetic demo", "threshold": t,
         "fraud_rate": float(y.mean()),
         "pr_auc": {"Logistic Regression": float(average_precision_score(y, lr.predict_proba(T)[:, 1])),
                    "Random Forest": float(average_precision_score(y, pt)),
                    "Neural network (on PCA)": float(average_precision_score(y, nn.predict_proba(pca.transform(T))[:, 1]))},
         "precision": float(precision_score(y, pt >= t, zero_division=0)),
         "recall": float(recall_score(y, pt >= t)),
         "loss_without_model": float(amt[y == 1].sum()), "cost_with_model": cost(y, pt, amt, t)}

    os.makedirs("artifacts", exist_ok=True)
    if not real:
        os.makedirs("data", exist_ok=True)
        d.to_csv("data/demo_payments.csv", index=False)
    joblib.dump({"imp": imp, "rf": rf, "nn": nn, "pca": pca, "threshold": t,
                 "odd_cut": float(np.quantile(pca_error(pca, X), .99)),
                 "reference": tr[FEATURES].sample(min(5000, len(tr)), random_state=7)},
                "artifacts/model.joblib")
    te[FEATURES + ["isFraud"]].head(5000).to_csv("artifacts/stream.csv", index=False)
    te[FEATURES + ["isFraud"]].assign(risk=pt, alert=pt >= t, lr_risk=lr.predict_proba(T)[:, 1],
        nn_risk=nn.predict_proba(pca.transform(T))[:, 1]).to_csv("artifacts/powerbi_scored.csv", index=False)
    m["importance"] = dict(zip(FEATURES, map(float, rf.feature_importances_)))
    json.dump(m, open("artifacts/metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))
    powerbi_kit.build()

if __name__ == "__main__":
    main()
