"""Collect the per-item predictions from the notebooks' result folders into predictions/.

    python scripts/export_predictions.py --root /content/drive/MyDrive/llm-research --out predictions

The notebooks write their results to <root>/1A-pilot-v4, -v5, -v6 and -v7-cpu. This
script copies the prediction files, checks and key numbers, and removes every column
that holds text (inputs, free answers, comments): several source datasets do not allow
redistribution of their texts. The texts can be rebuilt with scripts/build_items.py and
joined back on (task, item_id, cond).
"""
import argparse
import glob
import json
import os
import shutil

import pandas as pd

TEXT_COLS = {"text", "clean", "answer", "free_answer (v4 check)", "restored", "free_text", "sentence", "Sentence",
             "premise", "hypothesis", "article", "question", "options", "key"}
MAX_LEN = 40   # any other string column longer than this is treated as text and removed
KEEP = {"labels.csv": {"label"}}   # label names and check descriptions are ours, not dataset text
KEEP.update({f"checks_{v}.csv": {"check", "detail"} for v in ("v4", "v5", "v6", "v7")})

# (output name, source folder, glob) for per-item files
TABLES = [
    ("main_v4", "1A-pilot-v4", "preds/*__*.csv"),            # 16 models x 5 tasks x 7 conditions (Sects. 4-6)
    ("probe_v4", "1A-pilot-v4", "probe/*__*.csv"),           # answer-format choice on dev (label-blind)
    ("freegen_v4", "1A-pilot-v4", "gen/*__*.csv"),           # free-generation check of the validity gate
    ("restored_seeds_v5", "1A-pilot-v5", "preds/*__*.csv"),  # restored condition and extra partial seeds
    ("prompts_v6", "1A-pilot-v6", "templates/*__*.csv"),     # paraphrase, English and hint prompts
    ("main_14b_v6", "1A-pilot-v6", "big/preds/*__*.csv"),    # Qwen2.5-14B, Qwen3-14B, phi-4
    ("probe_14b_v6", "1A-pilot-v6", "big/probe/*__*.csv"),
    ("freegen_14b_v6", "1A-pilot-v6", "big/gen/*__*.csv"),
    ("natural_v6", "1A-pilot-v6", "natural/*__*.csv"),       # comments typed without diacritics, raw and restored
]
# small files copied as they are (after the same text filter)
FILES = [
    ("validity_v4.csv", "1A-pilot-v4", "checks/validity.csv"),
    ("validity_14b_v6.csv", "1A-pilot-v6", "checks/validity_big.csv"),
    ("validity_prompts_v6.csv", "1A-pilot-v6", "checks/validity_templates.csv"),
    ("natural_items_v6.csv", "1A-pilot-v6", "data/natural_items.csv"),
    ("labels.csv", "1A-pilot-v5", "debug/labels.csv"),
] + [(f"checks_{v}.csv", f"1A-pilot-{v}", "checks/checks.csv") for v in ("v4", "v5", "v6")] + [
    ("checks_v7.csv", "1A-pilot-v7-cpu", "checks.csv")]
JSONS = [(f"key_numbers_{v}.json", f"1A-pilot-{v}", "key_numbers.json") for v in ("v4", "v5", "v6", "v7-cpu")]


def drop_text(df, keep=()):
    gone = [c for c in df.columns if c in TEXT_COLS and c not in keep]
    for c in df.columns:
        if c not in gone and c not in keep and df[c].dtype == object and df[c].astype(str).str.len().max() > MAX_LEN:
            gone.append(c)
    return df.drop(columns=gone), gone


def from_name(path):
    task, model = os.path.basename(path)[:-4].split("__", 1)
    return task, model.replace("__", "/")


ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="folder that holds 1A-pilot-v4, -v5, -v6, -v7-cpu")
ap.add_argument("--out", default="predictions")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
manifest = []

for name, folder, pattern in TABLES:
    paths = sorted(glob.glob(os.path.join(args.root, folder, pattern)))
    if not paths:
        print(f"! {name}: no files at {folder}/{pattern}")
        continue
    parts = []
    for p in paths:
        d = pd.read_csv(p, keep_default_na=False)
        task, model = from_name(p)
        d.insert(0, "task", d.pop("task") if "task" in d else task)
        d.insert(1, "model", d.pop("model") if "model" in d else model)
        parts.append(d)
    df, gone = drop_text(pd.concat(parts, ignore_index=True))
    df.to_csv(os.path.join(args.out, f"{name}.csv.gz"), index=False)
    manifest.append({"file": f"{name}.csv.gz", "source": f"{folder}/{pattern}", "source_files": len(paths),
                     "rows": len(df), "columns": " ".join(df.columns), "removed": " ".join(gone)})
    print(f"✓ {name}: {len(paths)} files, {len(df)} rows; removed {gone or 'nothing'}")

for name, folder, rel in FILES:
    p = os.path.join(args.root, folder, rel)
    if not os.path.exists(p):
        print(f"! {name}: missing {folder}/{rel}")
        continue
    df, gone = drop_text(pd.read_csv(p, keep_default_na=False), KEEP.get(name, ()))
    df.to_csv(os.path.join(args.out, name), index=False)
    manifest.append({"file": name, "source": f"{folder}/{rel}", "source_files": 1, "rows": len(df),
                     "columns": " ".join(df.columns), "removed": " ".join(gone)})
    print(f"✓ {name}: {len(df)} rows; removed {gone or 'nothing'}")

for name, folder, rel in JSONS:
    p = os.path.join(args.root, folder, rel)
    if os.path.exists(p):
        json.load(open(p, encoding="utf-8"))   # must be valid JSON
        shutil.copy(p, os.path.join(args.out, name))
        manifest.append({"file": name, "source": f"{folder}/{rel}", "source_files": 1})
        print(f"✓ {name}")
    else:
        print(f"! {name}: missing {folder}/{rel}")

pd.DataFrame(manifest).to_csv(os.path.join(args.out, "MANIFEST.csv"), index=False)
print(f"\n{len(manifest)} files in {args.out}/ (see MANIFEST.csv). Check that no text column is left before you publish.")
