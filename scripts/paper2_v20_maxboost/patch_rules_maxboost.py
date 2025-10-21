import json, pathlib, re

ROOT = pathlib.Path(".")
RULES_FP = ROOT/"outputs/paper2_v20_maxboost/mapping/rules.v4.7.merged.json"
OUT_FP   = RULES_FP  # in-place

def upd(d, field):
    d.setdefault(field, {})
    d[field].setdefault("allowed", [])
    d[field].setdefault("aliases", {})
    d[field].setdefault("drop", [])
    return d[field]

with open(RULES_FP, encoding="utf-8") as f:
    R = json.load(f)

# ----- MODEL -----
M = upd(R, "Model")

# make sure canonical (gold) tokens are allowed
for tok in ["ALBEF","BLIP","BLIP-2","Flamingo","LLaVA","MiniGPT-4","InstructBLIP","XrayGPT",
            "CLIP","ViT","Swin","CvT","ResNet50","DenseNet","Transformer","BERT","GPT-2","LLaMA"]:
    if tok not in M["allowed"]:
        M["allowed"].append(tok)

# map your unknowns -> allowed (project to gold-friendly tokens)
aliases_model = {
    r"(?i)\brad[-\s]?dino\b|^dino(v2)?$": "ViT",
    r"(?i)\bgit\b": "ViT",
    r"(?i)\bcvt\b|^cvt$": "CvT",
    r"(?i)\bswin\b": "Swin",
    r"(?i)\bresnet(-\s*(18|34|50|101|152))?\b": "ResNet50",
    r"(?i)\bdensenet(-\s*121)?\b": "DenseNet",
    r"(?i)\btransformer\b|^t5$|^gpt[-\s]?3$|^opt([-\.]\d+([bk])?)?$|^idefics": "Transformer",
    r"(?i)\bdistilgpt(2)?\b": "GPT-2",
    r"(?i)\bbioclinicalbert|clinical[-\s]?bert|roberta|deberta\b": "BERT",
    r"(?i)\bllama|vicuna\b": "LLaMA",
    r"(?i)\balbef\b": "ALBEF",
    r"(?i)\bblip[-\s]?2\b|blip\s*v?2": "BLIP-2",
    r"(?i)\bblip\b": "BLIP",
    r"(?i)\bflamingo\b": "Flamingo",
    r"(?i)\bllava\b": "LLaVA",
    r"(?i)\bmini\s*gpt\s*[- ]?4|minigpt4\b": "MiniGPT-4",
    r"(?i)\binstructblip\b": "InstructBLIP",
    r"(?i)\bxraygpt\b": "XrayGPT",
    # ViT patterns like ViT-B/16, ViT-L/14, bare "L/14", "B/16", "14"/"16"/"32" near ViT-like mentions
    r"(?i)\b(vit|vision\s*transformer|dino(v2)?|clip)\b.*\b(14|16|32)\b": "ViT",
    # paper-specific stragglers in your audit:
    r"(?i)\bbiomedgpt(-[smb])?\b": "Transformer",
    r"(?i)\bgpt[-\s]?3\b": "Transformer",
    r"(?i)\bqlora\b|^lora$": "Transformer",   # training trick → dec maps to Transformer family in your gold
    r"(?i)\bclinical\s*longformer\b": "Transformer",
    r"(?i)\bmedvill\b": "Transformer",
    r"(?i)\br2gen\b": "Transformer",          # text generator family → canonical as Transformer in gold
    r"(?i)\bgit[-\s]?" : "ViT",
}
M["aliases"].update(aliases_model)

# optional: drop pure noise "Not reported"
if r"(?i)^not\s*reported$" not in M["drop"]:
    M["drop"].append(r"(?i)^not\s*reported$")

# ----- FAMILY -----
F = upd(R, "Family")
for tok in ["ALBEF","BLIP","BLIP-2","Flamingo","LLaVA","MiniGPT-4","InstructBLIP","XrayGPT"]:
    if tok not in F["allowed"]:
        F["allowed"].append(tok)
F["aliases"].update({
    r"(?i)\balbef\b": "ALBEF",
    r"(?i)\bblip[-\s]?2\b|blip\s*v?2": "BLIP-2",
    r"(?i)\bblip\b": "BLIP",
    r"(?i)\bflamingo\b": "Flamingo",
    r"(?i)\bllava\b|llava[-\s]?1\.?5": "LLaVA",
    r"(?i)\bmini\s*gpt\s*[- ]?4|minigpt4\b": "MiniGPT-4",
    r"(?i)\binstructblip\b": "InstructBLIP",
    r"(?i)\bxraygpt\b": "XrayGPT",
})

# ----- VISION ENC -----
VE = upd(R, "Vision Enc")
for tok in ["CLIP","ViT","Swin","CvT","ResNet50","DenseNet"]:
    if tok not in VE["allowed"]:
        VE["allowed"].append(tok)
VE["aliases"].update({
    r"(?i)\bclip\b": "CLIP",
    r"(?i)\b(vit|vision\s*transformer)\b": "ViT",
    r"(?i)\b(l|b)/(14|16|32)\b": "ViT",
    r"(?i)\b(dino(v2)?|rad[-\s]?dino)\b": "ViT",
    r"(?i)\bswin\b": "Swin",
    r"(?i)\bcvt\b": "CvT",
    r"(?i)\bresnet(-\s*(18|34|50|101|152))?\b": "ResNet50",
    r"(?i)\bdensenet(-\s*121)?\b": "DenseNet",
    # clean number-only leaks like "14", "16", "32]"
    r"(?i)^(14|16|32|\[?32\])$": "ViT",
})
for pat in [r"(?i)^transformer$", r"(?i)^self[-\s]?attention$",
            r"(?i)^\d{2}\]?$", r"(?i)^\d{2}$", r"(?i)^spatial\s*transformer$", r"(?i)^causal\s*transformer$"]:
    if pat not in VE["drop"]:
        VE["drop"].append(pat)

# ----- LANG DEC -----
LD = upd(R, "Lang Dec")
for tok in ["Transformer","BERT","GPT-2","LLaMA","GRU","LSTM"]:
    if tok not in LD["allowed"]:
        LD["allowed"].append(tok)
LD["aliases"].update({
    r"(?i)\btransformer\b|^t5$|^gpt[-\s]?3$|^opt([-\.]\d+([bk])?)?$|^idefics|^biomedgpt$": "Transformer",
    r"(?i)\bbert\b|bioclinicalbert|clinical[-\s]?bert|roberta|deberta": "BERT",
    r"(?i)\bdistilgpt(2)?\b": "GPT-2",
    r"(?i)\bllama|vicuna\b": "LLaMA",
    r"(?i)\bgru\b": "GRU",
    r"(?i)\blstm\b": "LSTM",
    r"(?i)\bclinical\s*longformer\b": "Transformer",
})
for pat in [r"(?i)^not\s*reported$", r"(?i)^\d+\s*width$", r"(?i)^\d+\s*heads\]?$"]:
    if pat not in LD["drop"]:
        LD["drop"].append(pat)

# ----- OBJECTIVES -----
OBJ = upd(R, "Objectives")
# keep a small canonical set; expand as needed
for tok in ["Cross-entropy","Contrastive","ITM","Language modeling","Reconstruction","Triplet","Reinforcement learning"]:
    if tok not in OBJ["allowed"]:
        OBJ["allowed"].append(tok)
OBJ["aliases"].update({
    r"(?i)\bcross[-\s]?entropy\b|\bce\b|label\s*smoothing": "Cross-entropy",
    r"(?i)\bcontrastive\b|info[-\s]?nce|\bnce\b|itc": "Contrastive",
    r"(?i)\bitm\b|image[-\s]?text\s*matching": "ITM",
    r"(?i)\blanguage\s*model(ing)?\b|next[-\s]?token|causal\s*lm": "Language modeling",
    r"(?i)\breconstruction\b|autoencoder|mse|l2\s*loss|l1\s*loss": "Reconstruction",
    r"(?i)\btriplet(\s*margin\s*loss)?\b": "Triplet",
    r"(?i)\breinforcement\s*learning\b|rlhf|\brl\b": "Reinforcement learning",
})
if r"(?i)^not\s*reported$" not in OBJ["drop"]:
    OBJ["drop"].append(r"(?i)^not\s*reported$")

# ----- METRICS (primary) -----
MET = upd(R, "Metrics (primary)")
# keep existing allowed; add frequent synonyms
for tok in ["BLEU","ROUGE","CIDEr","METEOR","BERTScore","SPICE","F1","Accuracy",
            "AUC","Dice","IoU","Jaccard","MCC","MRR","Hits@K","P@K","Perplexity","CheXpert"]:
    if tok not in MET["allowed"]:
        MET["allowed"].append(tok)
MET["aliases"].update({
    r"(?i)\bmiou\b": "IoU",
    r"(?i)\bdice\s*score\b": "Dice",
    r"(?i)\bpointing\s*game(\s*score)?\b": "Pointing Game",
    r"(?i)\bhit@k\b": "Hits@K",
    r"(?i)\bp@k\b": "P@K",
    r"(?i)\bgleu\b": "GLEU",
    r"(?i)\bbert[-\s]?score\b|bio[-\s]?clinicalbert\s*score": "BERTScore",
    r"(?i)\bchexpert\b": "CheXpert",
})
# harmless noise
for pat in [r"(?i)^specificity$", r"(?i)^sensitivity$", r"(?i)^binary\s*response\s*matching$",
            r"(?i)^feature$", r"(?i)^landmark$", r"(?i)^impression\)$", r"(?i)^forte(\s*\(degree)?$"]:
    if pat not in MET["drop"]:
        MET["drop"].append(pat)

# ----- RAG & PAIRED (ensure "Yes" is allowed explicitly) -----
for fld in ["RAG","Paired","VLM?"]:
    S = upd(R, fld)
    if "Yes" not in S["allowed"]:
        S["allowed"].append("Yes")
    S["aliases"].update({r"(?i)^yes$": "Yes"})

with open(OUT_FP, "w", encoding="utf-8") as f:
    json.dump(R, f, indent=2, ensure_ascii=False)

print("Patched:", OUT_FP)
