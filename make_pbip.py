"""Writes a Power BI Project (PayPrism.pbip) over powerbi/scored.csv."""
import json, os

def put(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)

TYPES = {"TransactionAmt": "double", "hour": "int64", "isFraud": "int64", "alert": "boolean",
         "risk": "double", "lr_risk": "double", "nn_risk": "double", "C1": "double", "D1": "double", "dist1": "double"}
M_TYPE = {"double": "type number", "int64": "Int64.Type", "boolean": "type logical"}
MEASURES = {
    "Payments": "COUNTROWS(scored)", "Alerts": "CALCULATE([Payments], scored[alert] = TRUE())",
    "Fraud Cases": "SUM(scored[isFraud])", "Fraud Rate": "DIVIDE([Fraud Cases], [Payments])",
    "Caught": "CALCULATE([Fraud Cases], scored[alert] = TRUE())", "Recall": "DIVIDE([Caught], [Fraud Cases])",
    "Precision": "DIVIDE([Caught], [Alerts])", "Average Risk": "AVERAGE(scored[risk])",
    "Amount Flagged": "CALCULATE(SUM(scored[TransactionAmt]), scored[alert] = TRUE())"}

def model():
    steps = ", ".join(f'{{"{c}", {M_TYPE[t]}}}' for c, t in TYPES.items())
    query = ['let', ' Source = Csv.Document(File.Contents(DataFolder & "scored.csv"), [Delimiter=",", Encoding=65001]),',
             ' Head = Table.PromoteHeaders(Source),', f' Typed = Table.TransformColumnTypes(Head, {{{steps}}}, "en-US")', 'in Typed']
    table = {"name": "scored",
             "columns": [{"name": c, "dataType": t, "sourceColumn": c, "summarizeBy": "none"} for c, t in TYPES.items()],
             "measures": [{"name": n, "expression": e, **({"formatString": "0.0%"} if n in ("Fraud Rate", "Recall", "Precision", "Average Risk") else {})} for n, e in MEASURES.items()],
             "partitions": [{"name": "scored", "mode": "import", "source": {"type": "m", "expression": query}}]}
    return {"compatibilityLevel": 1567, "model": {"culture": "en-US", "defaultPowerBIDataSourceVersion": "powerBI_V3", "tables": [table],
            "expressions": [{"name": "DataFolder", "kind": "m", "expression": '"C:\\payprism\\powerbi\\" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]'}]}}

def visual(name, kind, x, y, w, h, roles):
    """roles: {role: [(field, is_measure)]}"""
    select, projections = [], {}
    for role, fields in roles.items():
        for field, is_measure in fields:
            ref = f"scored.{field}"
            select.append({"Measure" if is_measure else "Column": {"Expression": {"SourceRef": {"Source": "s"}}, "Property": field}, "Name": ref})
            projections.setdefault(role, []).append({"queryRef": ref})
    pos = {"x": x, "y": y, "z": 0, "width": w, "height": h}
    config = {"name": name, "layouts": [{"id": 0, "position": pos}], "singleVisual": {"visualType": kind, "projections": projections,
              "prototypeQuery": {"Version": 2, "From": [{"Name": "s", "Entity": "scored", "Type": 0}], "Select": select}}}
    return {**pos, "config": json.dumps(config), "filters": "[]"}

def page(i, title, cards, charts):
    visuals = [visual(f"p{i}c{k}", "card", 20 + k * 315, 20, 295, 140, {"Values": [(m, True)]}) for k, m in enumerate(cards)]
    for k, (kind, roles) in enumerate(charts):
        visuals.append(visual(f"p{i}g{k}", kind, 20 + k * 630, 180, 610, 520, roles))
    return {"name": f"page{i}", "displayName": title, "displayOption": 1, "width": 1280, "height": 720,
            "config": "{}", "filters": "[]", "visualContainers": visuals}

def chart(kind, category, measure):
    return kind, {"Category": [(category, False)], "Y": [(measure, True)]}

def build(root="powerbi"):
    put(f"{root}/PayPrism.pbip", {"version": "1.0", "artifacts": [{"report": {"path": "PayPrism.Report"}}], "settings": {"enableAutoRecovery": True}})
    put(f"{root}/PayPrism.SemanticModel/definition.pbism", {"version": "1.0", "settings": {}})
    put(f"{root}/PayPrism.SemanticModel/model.bim", model())
    put(f"{root}/PayPrism.Report/definition.pbir", {"version": "1.0", "datasetReference": {"byPath": {"path": "../PayPrism.SemanticModel"}}})
    pages = [page(1, "Overview", ["Payments", "Alerts", "Fraud Rate", "Amount Flagged"],
                  [chart("clusteredColumnChart", "hour", "Fraud Rate"), chart("lineChart", "hour", "Average Risk")]),
             page(2, "Alerts", ["Alerts", "Caught", "Precision", "Recall"],
                  [chart("clusteredColumnChart", "hour", "Alerts"),
                   ("tableEx", {"Values": [("hour", False), ("TransactionAmt", False), ("risk", False), ("alert", False)]})])]
    put(f"{root}/PayPrism.Report/report.json", {"config": json.dumps({"version": "5.43"}), "layoutOptimization": 0, "sections": pages})

if __name__ == "__main__":
    build()
