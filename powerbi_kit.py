"""Builds the Power BI kit: data, theme, DAX measures, guide, preview images and a zip."""
import glob, json, os, zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import make_pbip

V, P = "#8b5cf6", "#ff4fa3"
DAX = """Payments = COUNTROWS(scored)
Alerts = CALCULATE([Payments], scored[alert] = TRUE())
Fraud Cases = SUM(scored[isFraud])
Fraud Rate = DIVIDE([Fraud Cases], [Payments])
Caught = CALCULATE([Fraud Cases], scored[alert] = TRUE())
Recall = DIVIDE([Caught], [Fraud Cases])
Precision = DIVIDE([Caught], [Alerts])
Amount Flagged = CALCULATE(SUM(scored[TransactionAmt]), scored[alert] = TRUE())
"""
GUIDE = """Build the report in Power BI Desktop
1. Get data > Text/CSV > scored.csv. Keep the table name "scored". Set alert to True/False.
2. View > Themes > Browse for themes > theme.json
3. Add each line of measures.dax as a New measure.
Page 1 Overview: cards Payments, Alerts, Fraud Rate, Amount Flagged; line chart Fraud Rate by hour.
Page 2 Alerts: table of alert rows sorted by risk; slicer on hour.
Page 3 Model: cards Precision, Recall; matrix isFraud x alert.
"""

def figure(title, cards, left, right, name):
    fig = plt.figure(figsize=(12, 6.75), facecolor="white")
    fig.text(.04, .93, f"PayPrism: {title}", size=20, weight="bold", color="#3b1d8f")
    for i, (k, v) in enumerate(cards):
        fig.text(.04 + i * .24, .77, f"{v}\n{k}", size=15, color="#1e1242", linespacing=1.6,
                 bbox=dict(boxstyle="round,pad=.8", fc="#f3eeff", ec=V))
    for k, (heading, series) in enumerate([left, right]):
        ax = fig.add_axes([.06 + k * .49, .09, .42, .55])
        ax.bar(series.index.astype(str), series.values, color=[V, P][k])
        ax.set_title(heading)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(f"powerbi/preview/{name}.png", dpi=110)
    plt.close(fig)

def build():
    for folder in ("powerbi/preview", "powerbi/screenshots"):
        os.makedirs(folder, exist_ok=True)
    d = pd.read_csv("artifacts/powerbi_scored.csv")
    a = d[d.alert]
    band = pd.cut(d.TransactionAmt, [0, 25, 50, 100, 200, 500, 1e12], labels=["<25", "25-50", "50-100", "100-200", "200-500", "500+"])
    figure("overview", [("Payments", f"{len(d):,}"), ("Alerts", f"{len(a):,}"), ("Fraud rate", f"{d.isFraud.mean():.1%}"), ("Amount flagged", f"{a.TransactionAmt.sum():,.0f}")],
           ("Fraud rate by hour", d.groupby("hour").isFraud.mean()), ("Fraud rate by amount", d.groupby(band, observed=False).isFraud.mean()), "1_overview")
    caught = int(a.isFraud.sum())
    figure("alerts and model", [("Caught", caught), ("Missed", int(d.isFraud.sum()) - caught), ("Precision", f"{caught / max(len(a), 1):.0%}"), ("Recall", f"{caught / max(d.isFraud.sum(), 1):.0%}")],
           ("Alerts by hour", a.groupby("hour").size()), ("Alerts by amount", band[d.alert].value_counts().sort_index()), "2_alerts")
    json.dump({"name": "PayPrism", "dataColors": [V, P, "#0891b2", "#5b21b6"], "background": "#ffffff", "foreground": "#1e1242", "tableAccent": V}, open("powerbi/theme.json", "w"))
    open("powerbi/measures.dax", "w").write(DAX)
    open("powerbi/BUILD_GUIDE.txt", "w").write(GUIDE)
    d.to_csv("powerbi/scored.csv", index=False)
    make_pbip.build()
    with zipfile.ZipFile("artifacts/powerbi_kit.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write("powerbi/scored.csv", "scored.csv")
        for f in ["powerbi/theme.json", "powerbi/measures.dax", "powerbi/BUILD_GUIDE.txt"] + glob.glob("powerbi/preview/*.png") + glob.glob("powerbi/PayPrism*") + glob.glob("powerbi/PayPrism.*/*"):
            if os.path.isdir(f):
                continue
            z.write(f, os.path.relpath(f, "powerbi"))
