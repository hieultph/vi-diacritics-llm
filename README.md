# Reading Without Diacritics

Code and per-item predictions for the paper *Reading Without Diacritics: How Open LLMs Lose, and Partly Recover, Vietnamese Understanding When Tone Marks Disappear* (Hieu T. P. Le; under review).

Vietnamese is often typed without diacritics: unaccented *ban* may be *bạn* (friend), *bán* (sell) or *bàn* (table). We measure how much 19 open LLMs (1.5–14B parameters) lose on such text in five zero-shot tasks, which models lose less, what predicts their errors, and what recovers the loss.

This repository contains:

| Folder | What it holds |
|---|---|
| [`vidiac/`](vidiac/) | **Noise suite**: full and partial diacritic removal, teen code and their mix, plus the code that downloads, cleans and samples the five test sets |
| [`scripts/`](scripts/) | `build_items.py` rebuilds every test item under every condition; `export_predictions.py` collects the notebooks' per-item results |
| [`tests/`](tests/) | Unit tests for the noise suite |
| [`notebooks/`](notebooks/) | The six Colab notebooks that produced every number in the paper. Each step runs automatic checks and stops on a failure |
| [`predictions/`](predictions/) | Per-item predictions of every model, without the dataset texts (see [its README](predictions/README.md)) |

## Quick start: the noise suite

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
pytest -q tests
```

```python
from vidiac import make_noisy, strip_diacritics, teencode

strip_diacritics("Tôi muốn đặt vé máy bay")          # 'Toi muon dat ve may bay'
make_noisy("Giảng viên dạy rất nhiệt tình", "partial50", item_key="ex1", field="sentence")
teencode("Không được, giảng viên ơi")                # 'ko dc, gv ơi'
```

Conditions: `clean`, `partial25`, `partial50`, `partial75` (diacritics removed from that share of the accented words, chosen at random), `strip` (all removed), `teencode` (informal chat spellings from a hand-written table) and `mixed` (teen code, then 50% removal). The random choice depends only on the item and the condition, so the same item always gets the same noisy text. The extra draws used for the seed-stability check are `partial25_s2` … `partial75_s3`.

## Rebuild the test items

```bash
python scripts/build_items.py --out items/ --seeds
```

This downloads the five datasets from Hugging Face, applies the paper's cleaning (NFC, duplicates, items under 3 syllables and items without any diacritic removed) and balanced sampling (seed 42), and writes `items/test_items.csv` (1,835 items × 7 conditions, plus the six extra draws with `--seeds`), `items/dev_items.csv` and `items/cleaning_log.csv`. The code is the same as in `notebooks/01_main.ipynb`, so `(task, item_id, cond)` matches the prediction files.

## Reproduce the paper

The notebooks run on Google Colab and write their results to Google Drive. Run them in order; each reads the results of the earlier ones and checks that it reproduces them.

| Notebook | Paper | Hardware | Results folder on Drive |
|---|---|---|---|
| [`01_main.ipynb`](notebooks/01_main.ipynb) | Sects. 3–6: data, noise, prompts, validity gate, RQ1–RQ3 for 16 models | L4 GPU, 3–4 h | `llm-research/1A-pilot-v4/` |
| [`02_restoration_and_seeds.ipynb`](notebooks/02_restoration_and_seeds.ipynb) | Sect. 7: diacritic restoration; Sect. 5: extra noise seeds | L4 GPU, 2.5–3.5 h | `llm-research/1A-pilot-v5/` |
| [`03_prompts_14b_natural.ipynb`](notebooks/03_prompts_14b_natural.ipynb) | Sect. 4: other prompts; Sect. 5: 14B models; Sect. 7: the hint and comments typed without diacritics | L4, then A100 80 GB | `llm-research/1A-pilot-v6/` |
| [`04_additional_analyses.ipynb`](notebooks/04_additional_analyses.ipynb) | Few-cluster inference, noisy-input prior, mechanism checks, final figures | CPU, minutes | `llm-research/1A-pilot-v7-cpu/` |
| [`05_checks_main.ipynb`](notebooks/05_checks_main.ipynb) | Gate sensitivity, adapted models, teen code at equal dose | CPU, minutes | `llm-research/1A-pilot-v4/followup/` |
| [`06_checks_restoration.ipynb`](notebooks/06_checks_restoration.ipynb) | Restorer errors, sign of the broken-syllable effect | CPU, minutes | `llm-research/1A-pilot-v5/followup/` |

Inside the notebooks, the results folders keep their working names (v4 = 01, v5 = 02, v6 = 03, v7 = 04).

How to run one: open it in Colab, choose the runtime in the table, then **Runtime → Run all** and allow Google Drive. Results are saved per (model, task), so after a disconnect you run all again and only the missing parts run. The Llama-3.2-3B model is gated: accept its licence on Hugging Face and add your token as the Colab secret `HF_TOKEN` (never paste a token into a cell). The notebooks install the current `transformers` and `accelerate`; we did not pin versions, so small numerical differences are possible with later releases. The clean-item re-scoring checks in notebooks 02 and 03 tell you whether your run reproduces ours.

Notebook 04, step C2, needs a hand-annotated file (`natural_sample_100_annotated.csv`) that is not released because it contains ViHSD comments. Without it the notebook stops at C2; everything before C2 is already saved.

## Data and models

We do not redistribute dataset texts. They are downloaded from the original sources:

| Task | Dataset | Licence |
|---|---|---|
| Sentiment | UIT-VSFC, [`uitnlp/vietnamese_students_feedback`](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) | not stated on the card; research use |
| Emotion | UIT-VSMEC, [`ura-hcmut/UIT-VSMEC`](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC) | CC BY-NC-SA 4.0 |
| Hate speech | UIT-ViHSD, [`ura-hcmut/UIT-ViHSD`](https://huggingface.co/datasets/ura-hcmut/UIT-ViHSD) | CC BY-NC-SA 4.0 |
| Inference | XNLI (vi), [`facebook/xnli`](https://huggingface.co/datasets/facebook/xnli) | CC BY-NC 4.0 |
| Reading | ViMMRC, [`ura-hcmut/ViMMRC`](https://huggingface.co/datasets/ura-hcmut/ViMMRC) | CC BY-NC-ND 4.0 |

ViHSD contains offensive content. The diacritic restorer is [`peterhung/vietnamese-accent-marker-xlm-roberta`](https://huggingface.co/peterhung/vietnamese-accent-marker-xlm-roberta) (Apache-2.0). The 19 LLMs are listed in the paper (Table 2) and in `notebooks/01_main.ipynb`; each keeps its own licence.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Predictions: CC BY 4.0. The datasets and models keep their own licences.

## Citation

```bibtex
@unpublished{le2027diacritics,
  title  = {Reading Without Diacritics: How Open {LLMs} Lose, and Partly Recover, {Vietnamese} Understanding When Tone Marks Disappear},
  author = {Le, Hieu T. P.},
  note   = {Under review},
  year   = {2027}
}
```
