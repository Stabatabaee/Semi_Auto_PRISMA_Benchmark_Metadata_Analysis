#!/usr/bin/env python3
import json,sys,re,pathlib
run_dir = pathlib.Path(sys.argv[1])

GOLD = {
 "Vision Enc":{"CLIP","CNN","CvT","DenseNet","Not reported","ResNet50","Swin","ViT"},
 "Lang Dec":{"BERT","Bi-LSTM","DistilGPT2","GPT-2","GPT-3","GRU","LLaMA","LSTM","T5","Transformer","Vicuna"},
 "Fusion":{"co-attention","cross-attention"},
 "Objectives":{"ITM","contrastive","coverage","cross-entropy"},
 "Task":{"Radiology report generation","report-generation","zero-shot classification"},
 "Metrics (primary)":{"BLEU","Not reported","ROUGE"},
}

def split_list(s): return [t.strip() for t in (s or "").split(",") if t.strip()]
def dedup(seq):
    seen=set(); out=[]
    for v in seq:
        if v and v not in seen:
            seen.add(v); out.append(v)
    return out

def nv(tok):
    t=tok.strip(); tl=t.lower()
    if t in GOLD["Vision Enc"]: return t
    if tl.startswith("resnet"): return "ResNet50"
    if "swin" in tl: return "Swin"
    if tl.startswith("vit") or tl in {"vit-b","vit-g","vit-b/16","vitalii","vitali","vital","vit-g/14"}: return "ViT"
    if tl.startswith("cvt"): return "CvT"
    if tl in {"vgg19","vgg-16","vgg","efficientnet","inception","hrnet","resnet-18"}: return "CNN"
    if tl in {"blip-2","q-former","llava"}: return "ViT"
    if tl in {"medclip","biomedclip"}: return "CLIP"
    if t=="32": return ""
    return t if t in GOLD["Vision Enc"] else ""

def nl(tok):
    t=tok.strip(); tl=t.lower()
    if t in GOLD["Lang Dec"]: return t
    if tl in {"bilstm","bi-lstm","bi lstm"}: return "Bi-LSTM"
    if "decoder" in tl: return "Transformer"
    if tl=="gpt-3.5": return "GPT-3"
    if tl=="llava": return "LLaMA"
    if tl in {"not reported","n/a","na"}: return ""
    return t if t in GOLD["Lang Dec"] else ""

def nf(tok):
    t=tok.strip(); tl=t.lower()
    if t in GOLD["Fusion"]: return t
    if tl in {"coattention","co attention"}: return "co-attention"
    if tl in {"cross attention","cross-attention"}: return "cross-attention"
    if tl in {"self-attention","multi-head attention","multihead attention","channel attention",
              "memory-guided attention","entities-enhanced multi-head attention",
              "visual–textual alignment","visual-textual alignment","visual\u2013textual alignment",
              "visual–label alignment","visual-label alignment","visual\u2013label alignment",
              "early fusion","late fusion","gated"}: return "cross-attention"
    return t if t in GOLD["Fusion"] else ""

def no(tok):
    t=tok.strip(); tl=t.lower()
    if t in GOLD["Objectives"]: return t
    if tl=="itm": return "ITM"
    if tl in {"xe","ce","cross entropy"}: return "cross-entropy"
    if tl in {"rl","mlm","nsp"}: return ""
    return t if t in GOLD["Objectives"] else ""

def nt(tok):
    t=tok.strip(); tl=t.lower()
    if t in GOLD["Task"]: return t
    if tl in {"radiology report generation","report generation","automatic medical reporting",
              "automatic report generation","cxr report generation","medical report generation"}:
        return "report-generation"
    if tl in {"vqa","visual question answering","medical vqa","cross-modal retrieval",
              "segmentation","classification","disease classification","linear classification",
              "interpretation of radiologic images","generation of cxr image-report pairs"}:
        return ""
    return t if t in GOLD["Task"] else ""

def nm(tok):
    t=tok.strip(); tl=t.lower()
    if t in GOLD["Metrics (primary)"]: return t
    if tl.startswith("bleu"): return "BLEU"
    if tl.startswith("rouge"): return "ROUGE"
    if tl in {"not reported","nr","n/a","na"}: return "Not reported"
    return ""

FIELDS = ["Vision Enc","Lang Dec","Fusion","Objectives","Task","Metrics (primary)"]
NORM = {"Vision Enc":nv,"Lang Dec":nl,"Fusion":nf,"Objectives":no,"Task":nt,"Metrics (primary)":nm}

for p in sorted(run_dir.rglob("*.json")):
    try:
        data=json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    changed=False
    for k in FIELDS:
        if k in data:
            toks = split_list(data.get(k,""))
            normed = [NORM[k](x) for x in toks]
            normed = dedup([x for x in normed if x])
            new = ", ".join(normed)
            if new != data.get(k,""):
                data[k]=new; changed=True
    if changed:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print("patched:", p.name)
print("done")
