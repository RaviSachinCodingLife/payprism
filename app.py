"""Streamlit dashboard for PayPrism."""
import base64, glob, io, json, os, zipfile
import numpy as np, pandas as pd, plotly.graph_objects as go, requests, streamlit as st
from websockets.sync.client import connect
from sklearn.metrics import confusion_matrix, precision_recall_curve

API = os.getenv("API_URL", "http://localhost:8000")
KEYS = ["TransactionAmt", "hour", "card1", "card2", "addr1", "dist1", "C1", "C2", "C13", "C14", "D1", "D15"]
PINK, AQUA, LIME, VIOLET = "#ff4fa3", "#0891b2", "#4d9a12", "#8b5cf6"
st.set_page_config(page_title="PayPrism", page_icon="assets/logo.svg", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@600;800&family=Manrope:wght@400;700&display=swap');
.stApp{background:radial-gradient(45rem 28rem at 8% 0%,#8b5cf630,transparent),radial-gradient(40rem 26rem at 100% 10%,#8b5cf61f,transparent),#fff;color:#1e1242;font-family:Manrope,sans-serif}
h1,h2,h3{font-family:Unbounded,sans-serif!important;color:#3b1d8f}header[data-testid="stHeader"]{background:transparent}
.hero{display:flex;gap:20px;align-items:center;padding:24px 28px;border-radius:30px;background:linear-gradient(120deg,#8b5cf633,#ffffffaa);border:1px solid #8b5cf655;box-shadow:0 10px 0 #8b5cf6,0 28px 45px #8b5cf640;margin-bottom:30px}
.hero img{width:86px;animation:float 4s ease-in-out infinite}.hero h1{margin:0;padding:0}.hero p{margin:4px 0 0}
@keyframes float{50%{transform:translateY(-8px)}}
.deck{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:16px;perspective:900px;margin:8px 0 20px}
.glass{padding:18px;border-radius:22px;background:linear-gradient(135deg,#fff,#8b5cf61a);border:1px solid #8b5cf640;border-bottom:5px solid #8b5cf6;box-shadow:0 16px 30px #8b5cf62e;transform:rotateX(9deg);transition:transform .25s}
.glass:hover{transform:translateY(-6px) scale(1.02)}.glass b{display:block;font:800 1.5rem Unbounded,sans-serif;color:#3b1d8f}.glass span{color:#6b5b95}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"],[data-testid="stImage"] img{border-radius:22px;border:1px solid #8b5cf633;box-shadow:0 16px 34px #8b5cf626;overflow:hidden}
.stButton button,.stDownloadButton button{border-radius:999px;border:0;color:#fff;font-weight:700;background:#8b5cf6;box-shadow:0 5px 0 #5b21b6}
.stTabs [data-baseweb="tab-list"]{gap:8px;flex-wrap:wrap}.stTabs [data-baseweb="tab"]{border-radius:999px;padding:6px 16px;background:#8b5cf614}
@media (prefers-reduced-motion:reduce){.glass,.glass:hover{transform:none}.hero img{animation:none}}
</style>""", unsafe_allow_html=True)

def cards(items):
    st.markdown('<div class="deck">' + "".join(f'<div class="glass"><span>{k}</span><b>{v}</b></div>' for k, v in items) + "</div>", unsafe_allow_html=True)

def style(fig, h=520):
    return fig.update_layout(template="plotly_white", paper_bgcolor="#fff", plot_bgcolor="rgba(0,0,0,0)", height=h, margin=dict(l=10, r=10, t=30, b=10))

try:
    metrics = requests.get(f"{API}/metrics", timeout=5).json()
except requests.RequestException:
    st.error("The API is not running. Start it with: uvicorn api:app --port 8000")
    st.stop()

ss = st.session_state
ss.setdefault("rows", []); ss.setdefault("cursor", 0)
logo = base64.b64encode(open("assets/logo.svg", "rb").read()).decode()
st.markdown(f'<div class="hero"><img src="data:image/svg+xml;base64,{logo}" alt="PayPrism logo"><div><h1>PayPrism</h1><p>See every risky payment from all sides. Data: {metrics["data"]}.</p></div></div>', unsafe_allow_html=True)
live = st.toggle("Live feed", value=True)

def pull():
    with connect(API.replace("http", "ws", 1) + "/ws") as ws:
        ws.send(json.dumps({"start": ss.cursor, "n": 25}))
        ss.rows = (ss.rows + json.loads(ws.recv()))[-500:]
    ss.cursor += 25

@st.fragment(run_every=3 if live else None)
def monitor():
    if live or not ss.rows:
        pull()
    d = pd.DataFrame(ss.rows)
    cards([("Payments scanned", ss.cursor), ("Alerts in view", int(d.alert.sum())),
           ("Unusual patterns", int(d.unusual.sum())), ("Amount flagged", f"{d[d.alert].TransactionAmt.sum():,.0f}")])
    fig = go.Figure(go.Scatter3d(x=d.pc1, y=d.pc2, z=d.risk, mode="markers", text=d.id,
        marker=dict(size=np.where(d.alert, 8, 4), color=d.risk, colorscale=[[0, "#c4b5fd"], [.3, VIOLET], [1, PINK]], opacity=.85),
        hovertemplate="%{text}<br>risk %{z:.1%}<extra></extra>"))
    fig.update_layout(scene=dict(xaxis_title="PCA 1", yaxis_title="PCA 2", zaxis_title="Risk"), uirevision="keep")
    st.plotly_chart(style(fig, 560), key="space")
    st.subheader("Alert queue")
    q = d[d.alert].sort_values("risk", ascending=False)[["id", "TransactionAmt", "hour", "risk", "unusual"]]
    if q.empty:
        st.info("No alerts yet. Keep the live feed on.")
    else:
        st.dataframe(q, hide_index=True)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["Live radar", "AI investigator", "Model health", "Predict", "Insights", "Power BI"] + ["Project"])
with tab1:
    monitor()
with tab2:
    st.button("Refresh alerts")
    alerts = {r["id"]: r for r in ss.rows if r["alert"]}
    if not alerts:
        st.info("No alerts to investigate yet. Press Refresh alerts after a few seconds.")
    else:
        pick = st.selectbox("Alert to investigate", list(alerts))
        r = alerts[pick]
        cards([("Risk", f"{r['risk']:.0%}"), ("Neural network risk", f"{r['nn_risk']:.0%}"), ("Amount", f"{r['TransactionAmt']:,.2f}"), ("Unusual", "Yes" if r["unusual"] else "No")])
        names, vals = list(r["reasons"]), list(r["reasons"].values())
        fig = go.Figure(go.Bar(x=vals[::-1], y=names[::-1], orientation="h", marker_color=[PINK if v > 0 else LIME for v in vals[::-1]]))
        st.plotly_chart(style(fig.update_layout(title="Why it was flagged (change in risk vs a typical value)"), 340))
        if st.button("Write case note"):
            n = requests.post(f"{API}/case-note", json=r, timeout=40).json()
            st.success(n["note"]); st.caption(f"Written by: {n['source']}")
with tab3:
    cards([("Precision", f"{metrics['precision']:.0%}"), ("Recall", f"{metrics['recall']:.0%}"),
           ("Loss with no model", f"{metrics['loss_without_model']:,.0f}"), ("Cost with model", f"{metrics['cost_with_model']:,.0f}")])
    st.plotly_chart(style(go.Figure(go.Bar(x=list(metrics["pr_auc"]), y=list(metrics["pr_auc"].values()), marker_color=[AQUA, PINK, LIME])).update_layout(title="PR-AUC on the newest 20% of data"), 340))
    if st.button("Check data drift") and ss.rows:
        res = requests.post(f"{API}/drift", json=[{k: r[k] for k in KEYS} for r in ss.rows], timeout=20).json()
        st.dataframe(pd.DataFrame([{"feature": k, "PSI": round(v, 3), "status": "drifting" if v > .2 else "watch" if v > .1 else "stable"} for k, v in res.items()]), hide_index=True)

def call(rows):
    res = requests.post(f"{API}/batch", json=json.loads(rows.to_json(orient="records")), timeout=120)
    res.raise_for_status()
    return pd.DataFrame(res.json())

with tab4:
    st.subheader("Try one payment")
    with st.form("one"):
        cols = st.columns(3)
        defaults = dict(zip(KEYS, [250.0, 2.0, 5000.0, 300.0, 300.0, 40.0, 2.0, 2.0, 12.0, 3.0, 10.0, 150.0]))
        vals = {k: cols[i % 3].number_input(k, value=v, min_value=0.0, max_value=23.0 if k == "hour" else None) for i, (k, v) in enumerate(defaults.items())}
        go_one = st.form_submit_button("Predict risk")
    if go_one:
        r = call(pd.DataFrame([vals])).iloc[0]
        st.plotly_chart(style(go.Figure(go.Indicator(mode="gauge+number", value=r.risk * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": VIOLET}, "threshold": {"value": metrics["threshold"] * 100, "line": {"color": PINK, "width": 5}}})), 300))
        if r.alert:
            st.error("Flagged for review. The pink line is the alert threshold.")
        else:
            st.success("Below the alert threshold.")
    st.subheader("Score a whole file")
    st.download_button("Download sample CSV", pd.read_csv("artifacts/stream.csv").head(200)[KEYS].to_csv(index=False), "sample.csv")
    up = st.file_uploader("Upload a CSV with the same columns (up to 5,000 rows)", type="csv")
    if up:
        raw = pd.read_csv(up)
        if not set(KEYS) <= set(raw.columns):
            st.error("Some columns are missing. Start from the sample CSV.")
        else:
            out = call(raw[KEYS].head(5000)).drop(columns="reasons")
            cards([("Rows scored", len(out)), ("Flagged", int(out.alert.sum()))])
            st.plotly_chart(style(go.Figure(go.Histogram(x=out.risk, marker_color=VIOLET)).update_layout(title="Risk spread"), 320))
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv")

with tab5:
    d = pd.read_csv("artifacts/powerbi_scored.csv")
    left, right = st.columns(2)
    hourly = d.groupby("hour")[["isFraud", "risk"]].mean()
    left.plotly_chart(style(go.Figure([go.Scatter(x=hourly.index, y=hourly[c], name=n, fill="tozeroy") for c, n in [("isFraud", "Actual fraud rate"), ("risk", "Predicted risk")]]).update_layout(title="Fraud by hour"), 360))
    imp = pd.Series(metrics["importance"]).sort_values()
    right.plotly_chart(style(go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=VIOLET)).update_layout(title="What the forest relies on"), 360))
    pr = go.Figure()
    for col, name in [("risk", "Random Forest"), ("lr_risk", "Logistic Regression"), ("nn_risk", "Neural network")]:
        p, rec, _ = precision_recall_curve(d.isFraud, d[col])
        pr.add_scatter(x=rec, y=p, name=name)
    left.plotly_chart(style(pr.update_layout(title="Precision vs recall", xaxis_title="Recall", yaxis_title="Precision"), 360))
    cm = confusion_matrix(d.isFraud, d.alert, labels=[0, 1])
    right.plotly_chart(style(go.Figure(go.Heatmap(z=cm, x=["Passed", "Flagged"], y=["Genuine", "Fraud"], text=cm, texttemplate="%{text}", colorscale="Purples")).update_layout(title="Confusion matrix"), 360))

with tab6:
    st.subheader("Power BI dashboard")
    shots = sorted(glob.glob("powerbi/screenshots/*.png"))
    if not shots:
        st.caption("Design previews drawn in Python. Add your Power BI screenshots to powerbi/screenshots to replace them.")
    for img in shots or sorted(glob.glob("powerbi/preview/*.png")):
        st.image(img)
    if os.path.exists("artifacts/powerbi_kit.zip"):
        st.download_button("Download Power BI kit (zip)", open("artifacts/powerbi_kit.zip", "rb").read(), "payprism_powerbi_kit.zip")

def project_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for folder, dirs, files in os.walk("."):
            dirs[:] = [x for x in dirs if x not in ("venv", ".venv", "__pycache__", ".git", "artifacts")]
            for f in files:
                if f not in (".env", "secrets.toml", "train_transaction.csv"):
                    z.write(os.path.join(folder, f))
    return buf.getvalue()

with tab7:
    st.subheader("About the project")
    st.write("PayPrism scores payments, explains each alert and helps a reviewer act on it.")
    cards([("Main model", "Random Forest"), ("Baseline", "Logistic Reg."), ("Second opinion", "Neural net"), ("Patterns", "PCA")])
    st.graphviz_chart('digraph{rankdir=TB;node[shape=box,style="rounded,filled",fillcolor="#f3eeff",color="#8b5cf6"];"Payment data"->"Clean and split by time"->"Train models"->"FastAPI"->"Streamlit website";"Train models"->"Power BI report";}')
    if os.path.exists("data/demo_payments.csv"):
        demo = pd.read_csv("data/demo_payments.csv")
        st.write(f"Demo dataset (synthetic): {len(demo):,} payments")
        st.dataframe(demo.head(100), hide_index=True)
        st.download_button("Download dataset", demo.to_csv(index=False), "demo_payments.csv")
    st.download_button("Download project zip", project_zip(), "payprism_project.zip")
