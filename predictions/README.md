# Per-item predictions

**Not filled yet.** The prediction files live in the Google Drive results folders of the notebooks. Fill this folder with:

```bash
python scripts/export_predictions.py --root /content/drive/MyDrive/llm-research --out predictions
```

(on Colab after mounting Drive, or locally on a downloaded copy of `llm-research/`). The script removes every text column, so the files hold no dataset text; join them with `scripts/build_items.py`'s output on `(task, item_id, cond)` to see the inputs. Check `MANIFEST.csv` before publishing.

| File | Rows: one per | Paper |
|---|---|---|
| `main_v4.csv.gz` | model × task × item × condition, 16 models ≤ 8B, 7 conditions | Sects. 4–6 |
| `restored_seeds_v5.csv.gz` | the `restored` condition and the extra partial draws `partialNN_s2/_s3` | Sects. 4, 7 |
| `prompts_v6.csv.gz` | model × task × item × {clean, strip} × prompt (`para`, `en`, `hint`) | Sects. 4, 7 |
| `main_14b_v6.csv.gz` | as `main_v4` (+ `restored`) for Qwen2.5-14B, Qwen3-14B, phi-4 | Sect. 5 |
| `natural_v6.csv.gz` | model × ViHSD comment typed without diacritics, raw and restored | Sect. 7 |
| `probe_*.csv.gz`, `freegen_*.csv.gz` | answer-format choice on dev; free-answer check of the validity gate | Sect. 3 |
| `validity_*.csv` | the validity gate per (model, task) | Sect. 3 |
| `checks_*.csv`, `key_numbers_*.json` | every automatic check and the numbers the notebooks report | all |

Main columns: `lp0`, `lp1`, … log-probability of each answer letter; `letter_mass` total probability on the letters; `pred_raw` the most probable letter; `pred` the prediction after dividing by the answer prior estimated on clean dev items (the scored answer); `label` the gold class index; `prefill` the answer prefix chosen on dev. `labels.csv` maps class indices to label names.

Licence: CC BY 4.0.
