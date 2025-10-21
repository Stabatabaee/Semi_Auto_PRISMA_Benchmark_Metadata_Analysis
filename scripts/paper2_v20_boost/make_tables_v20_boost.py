import json, csv, pathlib, statistics

EVAL_FP = pathlib.Path("outputs/paper2_v20_boost/reval/eval_all_models_v20_boost.json")
OUT_DIR = pathlib.Path("outputs/paper2_v20_boost/tables"); OUT_DIR.mkdir(parents=True, exist_ok=True)

def macro_by_model(J):
    rows=[]
    for model, md in J["groups"].items():
        per_field={}
        for _, fields in md["per_file"].items():
            for f, metr in fields.items():
                per_field.setdefault(f, {"a": [], "c": [], "y": []})
                per_field[f]["a"].append(float(metr["available"]))
                per_field[f]["c"].append(float(metr["coverage"]))
                per_field[f]["y"].append(float(metr["yield"]))
        fa=[statistics.mean(v["a"]) for v in per_field.values()] or [0.0]
        fc=[statistics.mean(v["c"]) for v in per_field.values()] or [0.0]
        fy=[statistics.mean(v["y"]) for v in per_field.values()] or [0.0]
        rows.append({"Model": model,
                     "Availability": statistics.mean(fa),
                     "Coverage": statistics.mean(fc),
                     "Yield": statistics.mean(fy)})
    return rows

def macro_across_models(J):
    A=C=Y=[]
    rows=macro_by_model(J)
    return {
        "Model": "Macro (all models)",
        "Availability": statistics.mean([r["Availability"] for r in rows]) if rows else 0.0,
        "Coverage": statistics.mean([r["Coverage"] for r in rows]) if rows else 0.0,
        "Yield": statistics.mean([r["Yield"] for r in rows]) if rows else 0.0
    }

def by_field_across_models(J):
    agg={}
    for _, md in J["groups"].items():
        for _, fields in md["per_file"].items():
            for f, metr in fields.items():
                agg.setdefault(f, {"a": [],"c": [],"y": []})
                agg[f]["a"].append(float(metr["available"]))
                agg[f]["c"].append(float(metr["coverage"]))
                agg[f]["y"].append(float(metr["yield"]))
    rows=[]
    for f,v in sorted(agg.items()):
        rows.append({
            "Field": f,
            "Availability": sum(v["a"])/len(v["a"]),
            "Coverage":     sum(v["c"])/len(v["c"]),
            "Yield":        sum(v["y"])/len(v["y"])
        })
    return rows

J=json.load(open(EVAL_FP, encoding="utf-8"))
pm=macro_by_model(J); macro=macro_across_models(J)
with open(OUT_DIR/"v20_boost_performance_by_model.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["Model","Availability","Coverage","Yield"])
    w.writeheader()
    for r in sorted(pm, key=lambda x: x["Model"]): w.writerow(r)
    w.writerow(macro)

fields=by_field_across_models(J)
with open(OUT_DIR/"v20_boost_performance_by_field.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["Field","Availability","Coverage","Yield"])
    w.writeheader()
    for r in fields: w.writerow(r)

print("Wrote", OUT_DIR/"v20_boost_performance_by_model.csv")
print("Wrote", OUT_DIR/"v20_boost_performance_by_field.csv")
