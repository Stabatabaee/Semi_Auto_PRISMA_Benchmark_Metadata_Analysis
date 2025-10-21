import json, csv, pathlib, statistics

EVAL_FP = pathlib.Path("outputs/paper2_v20_maxboost/reval/eval_union_v4_fuzzy.json")
OUT_DIR = pathlib.Path("outputs/paper2_v20_maxboost/tables"); OUT_DIR.mkdir(parents=True, exist_ok=True)

J=json.load(open(EVAL_FP, encoding="utf-8"))
union_md = J["groups"]["union"]

per_field = {}
for _, fields in union_md["per_file"].items():
    for f, metr in fields.items():
        per_field.setdefault(f, {"a":[], "c":[], "y":[]})
        per_field[f]["a"].append(float(metr["available"]))
        per_field[f]["c"].append(float(metr["coverage"]))
        per_field[f]["y"].append(float(metr["yield"]))

rows_field=[{"Field": f,
             "Availability": statistics.mean(v["a"]),
             "Coverage": statistics.mean(v["c"]),
             "Yield": statistics.mean(v["y"])}
            for f,v in per_field.items()]
rows_field.sort(key=lambda r: r["Field"])

with open(OUT_DIR/"maxboost_fuzzy_performance_by_field.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["Field","Availability","Coverage","Yield"])
    w.writeheader(); w.writerows(rows_field)

fa=[statistics.mean(v["a"]) for v in per_field.values()] or [0.0]
fc=[statistics.mean(v["c"]) for v in per_field.values()] or [0.0]
fy=[statistics.mean(v["y"]) for v in per_field.values()] or [0.0]
macro={"Model":"UNION+FUZZY (3 models)","Availability":statistics.mean(fa),"Coverage":statistics.mean(fc),"Yield":statistics.mean(fy)}

with open(OUT_DIR/"maxboost_fuzzy_performance_by_model.csv","w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f, fieldnames=["Model","Availability","Coverage","Yield"])
    w.writeheader(); w.writerow(macro)

print("Wrote", OUT_DIR/"maxboost_fuzzy_performance_by_model.csv")
print("Wrote", OUT_DIR/"maxboost_fuzzy_performance_by_field.csv")
