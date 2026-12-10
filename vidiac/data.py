"""Test and dev items: download, clean, sample and add noise.

Copied from notebooks/01_main.ipynb (Steps 0-2) without changes in behaviour. The
datasets are read from the Hugging Face parquet export; their texts are not
redistributed here (see the licences in README.md).
"""
import ast
import re

import pandas as pd

from .noise import SEED, CONDITIONS, nfc, strip_diacritics, make_noisy

PARQUET = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}/{}/0000.parquet"
LETTERS = "ABCDEFG"
TASKS = ["vsfc", "vsmec", "vihsd", "xnli", "vimmrc"]
TEST_PER_CLASS = {"vsfc": 150, "vsmec": 35, "vihsd": 150, "xnli": 150, "vimmrc": 60}
DEV_PER_CLASS = {"vsfc": 30, "vsmec": 15, "vihsd": 30, "xnli": 30, "vimmrc": 20}
MIN_SYLLABLES = 3

TASK_SPECS = {
    "vsfc": dict(source=("uitnlp/vietnamese_students_feedback", "default"), label_col="sentiment", classes=[0, 1, 2],
                 labels=["tiêu cực", "trung tính", "tích cực"],
                 fields=[("sentence", "Nhận xét: ")],
                 intro="Đọc nhận xét sau của một sinh viên về môn học và cho biết thái độ của nhận xét.",
                 labels_en=["negative", "neutral", "positive"], fields_en=["Feedback: "],
                 intro_en="Read the following student feedback about a course and state its attitude."),
    "vsmec": dict(source=("ura-hcmut/UIT-VSMEC", "default"), label_col="Emotion",
                  classes=["Enjoyment", "Sadness", "Anger", "Fear", "Disgust", "Surprise", "Other"],
                  labels=["vui vẻ", "buồn bã", "tức giận", "sợ hãi", "ghê tởm", "ngạc nhiên", "khác"],
                  fields=[("Sentence", "Bình luận: ")],
                  intro="Đọc bình luận mạng xã hội sau và cho biết cảm xúc chính mà nó thể hiện.",
                  labels_en=["enjoyment", "sadness", "anger", "fear", "disgust", "surprise", "other"],
                  fields_en=["Comment: "],
                  intro_en="Read the following social media comment and state the main emotion it expresses."),
    "vihsd": dict(source=("ura-hcmut/UIT-ViHSD", "default"), label_col="label_id", classes=[0, 1, 2],
                  labels=["bình thường (không có lời lẽ xấu)", "xúc phạm (lời lẽ thô tục nhưng không nhắm vào ai)",
                          "thù ghét (công kích, lăng mạ một người hay một nhóm người)"],
                  fields=[("free_text", "Bình luận: ")],
                  intro="Đọc bình luận mạng xã hội sau và phân loại nó.",
                  labels_en=["clean (no bad language)", "offensive (vulgar but not aimed at anyone)",
                             "hate (attacks or insults a person or a group)"], fields_en=["Comment: "],
                  intro_en="Read the following social media comment and classify it."),
    "xnli": dict(source=("facebook/xnli", "vi"), label_col="label", classes=[0, 1, 2],
                 labels=["kéo theo (giả thuyết chắc chắn đúng)", "trung lập (không xác định được)",
                         "mâu thuẫn (giả thuyết chắc chắn sai)"],
                 fields=[("premise", "Tiền đề: "), ("hypothesis", "Giả thuyết: ")],
                 intro="Cho một tiền đề và một giả thuyết. Hãy cho biết quan hệ giữa chúng.",
                 labels_en=["entailment (the hypothesis is definitely true)", "neutral (cannot be determined)",
                            "contradiction (the hypothesis is definitely false)"], fields_en=["Premise: ", "Hypothesis: "],
                 intro_en="Given a premise and a hypothesis, state the relation between them."),
    "vimmrc": dict(source=("ura-hcmut/ViMMRC", "default"), label_col="answer", classes=["A", "B", "C", "D"],
                   labels=None,   # the options are part of the item
                   fields=[("article", "Đoạn văn: "), ("question", "Câu hỏi: "), ("options", "Các lựa chọn:\n")],
                   intro="Đọc đoạn văn rồi trả lời câu hỏi trắc nghiệm.",
                   labels_en=None, fields_en=["Passage: ", "Question: ", "Options:\n"],
                   intro_en="Read the passage, then answer the multiple-choice question."),
}


def syllable_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text) if any(ch.isalpha() for ch in m.group())]


def load_split(task, split):
    """Download one split and remove duplicates, items under 3 syllables and items with no diacritic."""
    spec = TASK_SPECS[task]
    raw = pd.read_parquet(PARQUET.format(*spec["source"], split))
    if task == "vimmrc":
        # options as one field, one option per line; the letters are part of the text the model reads
        raw["options"] = ["\n".join(f"{l}. {nfc(o)}" for l, o in zip("ABCD", ast.literal_eval(x) if isinstance(x, str) else x))
                          for x in raw.options]
    fields = [f for f, _ in spec["fields"]]
    for f in fields:
        raw[f] = raw[f].map(nfc) if f != "options" else raw[f].map(lambda s: "\n".join(nfc(x) for x in s.split("\n")))
    raw = raw[raw[spec["label_col"]].isin(spec["classes"])].copy()
    raw["key"] = raw[fields].agg("\n".join, axis=1)
    n0 = len(raw)
    dup = raw.key.map(raw.key.value_counts()) > 1
    noisy_src = raw[[f for f in fields if f != "options"]].agg(" ".join, axis=1)
    short = noisy_src.map(lambda s: len(syllable_spans(s))) < MIN_SYLLABLES
    no_diac = raw.key.map(strip_diacritics) == raw.key
    keep = raw[~dup & ~short & ~no_diac].copy()
    log = {"task": task, "split": split, "rows": n0, "duplicates": int(dup.sum()), "short": int(short.sum()),
           "no_diacritics": int(no_diac.sum()), "kept": len(keep)}
    return keep, log


def sample(df, task, per_class, seed):
    """Balanced sample: `per_class` items per class, shuffled; adds `label` (class index) and `item_id`."""
    spec = TASK_SPECS[task]
    n_min = df[spec["label_col"]].value_counts().min()
    if n_min < per_class:
        raise ValueError(f"{task}: smallest class {n_min} < {per_class}")
    s = df.groupby(spec["label_col"]).sample(n=per_class, random_state=seed).sample(frac=1, random_state=seed)
    s = s.reset_index(drop=True)
    s["label"] = s[spec["label_col"]].map(spec["classes"].index)
    s["item_id"] = range(len(s))
    return s


def expand(df, task, conds):
    """One row per item and condition; noise is applied to each input field separately."""
    fields = [f for f, _ in TASK_SPECS[task]["fields"]]
    rows = []
    for r in df.itertuples(index=False):
        r = r._asdict()
        for c in conds:
            row = {"task": task, "item_id": r["item_id"], "label": r["label"], "cond": c}
            for f in fields:
                noisy = r[f] if f == "options" and c == "clean" else make_noisy(r[f], c, r["key"], f)
                row[f], row[f + "_clean"] = noisy, r[f]
            row["text"] = "\n".join(row[f] for f in fields)
            row["clean"] = "\n".join(row[f + "_clean"] for f in fields)
            rows.append(row)
    return pd.DataFrame(rows)


def build(tasks=TASKS, conds=CONDITIONS):
    """The paper's test and dev items. Returns (test, dev, cleaning log) as DataFrames."""
    test_rows, dev_rows, log = [], [], []
    for t in tasks:
        test, lt = load_split(t, "test")
        dev, ld = load_split(t, "validation")
        before = len(dev)
        dev = dev[~dev.key.isin(set(test.key))]
        ld["overlap_with_test"] = before - len(dev)
        log += [lt, ld]
        test_rows.append(expand(sample(test, t, TEST_PER_CLASS[t], SEED), t, conds))
        dev_rows.append(expand(sample(dev, t, DEV_PER_CLASS[t], SEED + 1), t, ["clean"]))
    return pd.concat(test_rows, ignore_index=True), pd.concat(dev_rows, ignore_index=True), pd.DataFrame(log)
