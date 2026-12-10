"""Noise suite: diacritic removal (full and partial), teen code, and their mix.

The functions are copied from notebooks/01_main.ipynb (Step 2) without changes in
behaviour, so the same item key gives the same noisy text as in the paper.
"""
import random
import re
import unicodedata

SEED = 42
CONDITIONS = ["clean", "partial25", "partial50", "partial75", "strip", "teencode", "mixed"]
LEVEL = {"clean": 0, "partial25": 25, "partial50": 50, "partial75": 75, "strip": 100}


def nfc(s):
    """NFC-normalise and collapse whitespace."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip()


def strip_diacritics(s):
    """Remove every Vietnamese diacritic (tone and vowel marks, and đ -> d)."""
    s = s.replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", s)


def partial_strip(text, rate, rng):
    """Strip the diacritics of a random share `rate` of the accented words."""
    words = text.split(" ")
    cand = [i for i, w in enumerate(words) if strip_diacritics(w) != w]
    chosen = set(rng.sample(cand, round(rate * len(cand))))
    return " ".join(strip_diacritics(w) if i in chosen else w for i, w in enumerate(words))


# Informal chat spellings (hand-written table)
TEENCODE = {
    "giáo viên": "gv", "giảng viên": "gv", "sinh viên": "sv", "bài tập": "bt", "học sinh": "hs",
    "không": "ko", "được": "dc", "gì": "j", "với": "vs", "mình": "mk", "rồi": "r",
    "vậy": "v", "bạn": "bn", "quá": "wa", "nhiều": "nhìu", "người": "ng", "trước": "trc",
    "cũng": "cx", "thôi": "thui", "biết": "bít", "yêu": "iu", "giờ": "h",
    "nhưng": "nhg", "lắm": "lém", "thích": "thik", "những": "nhữg", "hiểu": "hỉu",
}
_teen_re = re.compile(r"(?<!\w)(" + "|".join(sorted(map(re.escape, TEENCODE), key=len, reverse=True)) + r")(?!\w)",
                      re.IGNORECASE)


def teencode(text):
    """Replace words from TEENCODE by their chat spelling."""
    return _teen_re.sub(lambda m: TEENCODE[m.group(0).lower()], text)


def make_noisy(text, cond, item_key, field):
    """Apply condition `cond` to one field of one item.

    The random choice of words depends only on (SEED, item_key, cond, field), so it is
    reproducible and independent of item order. The extra draws of the seed-stability
    check are named "partial25_s2", ..., "partial75_s3" (notebook 02).
    """
    rng = random.Random(f"{SEED}|{item_key}|{cond}|{field}")
    if cond == "clean":
        return text
    if cond == "strip":
        return strip_diacritics(text)
    if cond.startswith("partial"):
        return partial_strip(text, int(cond[len("partial"):].split("_")[0]) / 100, rng)   # partialNN or partialNN_sK
    if cond == "teencode":
        return teencode(text)
    if cond == "mixed":
        return partial_strip(teencode(text), 0.5, rng)
    raise ValueError(cond)
