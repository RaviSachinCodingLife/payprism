# PayPrism
Real-time transaction fraud detector with an AI investigator.

**Models:** Logistic Regression (baseline), Random Forest (main, drives alerts), neural network (second opinion), PCA (network inputs, unusual patterns, 3D map).
**Also:** per-payment explanations, cost-based threshold, PSI drift check, Gemini case notes, WebSocket feed, Power BI export.

## Run
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python train.py
    uvicorn api:app --port 8000      # terminal 1
    streamlit run app.py             # terminal 2

Or: `docker compose up --build`

## Real data
Accept the rules of the Kaggle "IEEE-CIS Fraud Detection" competition, put `train_transaction.csv` in `data/`, run `python train.py` again and restart the API.
Without it the app uses **synthetic data**. Do not quote synthetic metrics as real results.

## Gemini (optional)
Set `GEMINI_API_KEY`. Without it, case notes use a template.

## Power BI
Import `artifacts/powerbi_scored.csv`.

## Limits
The live feed replays held-out transactions. The API has no authentication. Review cost (5) is an assumption.

## Power BI
The website's Power BI tab offers a kit zip (data, theme, DAX, build steps). It contains no .pbix: build the report in Power BI Desktop, then save screenshots to `powerbi/screenshots/`.

## Open the Power BI report
1. Unzip to C:\payprism (or change the DataFolder parameter in Transform data > Edit parameters; keep the trailing backslash).
2. In Power BI Desktop, enable File > Options > Preview features > Power BI Project (.pbip) if it is listed, then open powerbi/PayPrism.pbip.
3. Click Refresh, then File > Save as > PayPrism.pbix.
4. Apply powerbi/theme.json from View > Themes.

## Dataset
data/demo_payments.csv is synthetic, not real transactions.
