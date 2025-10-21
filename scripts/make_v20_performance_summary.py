import csv, json, pathlib, statistics

# Inputs
per_model_csv = pathlib.Path("outputs/camera_ready/performance/v20/tables/v20_performance_by_model.csv")
eval_json     = pathlib.Path("outputs/tables/eval_all_models_reval_v20.json")

# Output
out = pathlib.Path("outputs/camera_ready/performance/v20/tables/v20_performance_summary.csv")
out.parent.mkdir(parents=True, exist_ok=True)

# --- Load per-model rows from the CSV (already macro-averaged per model) ---
rows = []
with open(per_model_csv, newline='', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append({
            "Model": r["Model"],
            "Availability": float(r["Availability"]),
            "Coverage": float(r["Coverage"]),
            "Yield": float(r["Yield"]),
        })

# --- Recompute a macro row across ALL models from JSON by flattening files x fields ---
J = json.load(open(eval_json, encoding="utf-8"))

all_avail, all_cov, all_yield = [], [], []

for model, md in J.get("groups", {}).items():
    if model.endswith(".error"):
        continue
    # md["per_file"] :: dict[paper_id] -> dict[field_name] -> metrics
    for fields in md.get("per_file", {}).values():
        if not isinstance(fields, dict):
            continue
        for metrics in fields.values():
            # metrics should be a dict with keys available/coverage/yield
            if not isinstance(metrics, dict):
                continue
            a = metrics.get("available")
            c = metrics.get("coverage")
            y = metrics.get("yield")
            # be defensive about types
            try:
                if a is not None: all_avail.append(float(a))
                if c is not None: all_cov.append(float(c))
                if y is not None: all_yield.append(float(y))
            except (TypeError, ValueError):
                pass

macro_row = {
    "Model": "Macro (all models)",
    "Availability": statistics.mean(all_avail) if all_avail else 0.0,
    "Coverage":     statistics.mean(all_cov)   if all_cov   else 0.0,
    "Yield":        statistics.mean(all_yield) if all_yield else 0.0,
}

# Append macro row at the bottom
rows.append(macro_row)

# --- Write combined CSV ---
with open(out, "w", newline='', encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["Model","Availability","Coverage","Yield"])
    w.writeheader()
    w.writerows(rows)

print("Wrote", out)
