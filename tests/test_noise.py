import random

from vidiac.noise import make_noisy, partial_strip, strip_diacritics, teencode

TEXT = "Giảng viên dạy rất nhiệt tình nhưng bài tập không được chấm kỹ, sinh viên cũng không hiểu lắm"


def test_strip():
    assert strip_diacritics("Tôi muốn đặt vé máy bay") == "Toi muon dat ve may bay"
    s = make_noisy(TEXT, "strip", "k", "f")
    assert strip_diacritics(s) == s


def test_partial_changes_only_diacritics():
    for c in ["partial25", "partial50", "partial75", "partial50_s2"]:
        s = make_noisy(TEXT, c, "k", "f")
        assert strip_diacritics(s) == strip_diacritics(TEXT)
        assert len(s.split(" ")) == len(TEXT.split(" "))


def test_partial_rate():
    words = TEXT.split(" ")
    cand = [w for w in words if strip_diacritics(w) != w]
    s = partial_strip(TEXT, 0.5, random.Random(0)).split(" ")
    assert sum(a != b for a, b in zip(words, s)) == round(0.5 * len(cand))


def test_deterministic_and_seeded():
    a = make_noisy(TEXT, "partial50", "item1", "sentence")
    assert a == make_noisy(TEXT, "partial50", "item1", "sentence")
    assert a != make_noisy(TEXT, "partial50_s2", "item1", "sentence")


def test_teencode():
    assert teencode("Không được, giảng viên ơi") == "ko dc, gv ơi"
    assert make_noisy(TEXT, "clean", "k", "f") == TEXT
    m = make_noisy(TEXT, "mixed", "k", "f")
    assert "ko" in m and "gv" in m.lower()
