# Per-item predictions

Every model's prediction for every test item, condition and prompt, as used for the numbers in the paper (30 MB). The files were made with

```bash
python scripts/export_predictions.py --root /content/drive/MyDrive/llm-research --out predictions
```

on Colab from the notebooks' Drive results folders. The script removes every column that holds dataset text, so the files contain no inputs, comments or free answers; join them with the output of `scripts/build_items.py` on `(task, item_id, cond)` to see the inputs. `MANIFEST.csv` lists, for each file, its source, row count, columns and the removed columns.

| File | Rows: one per | Paper |
|---|---|---|
| `main_v4.csv.gz` | model × task × item × condition, 16 models ≤ 8B, 7 conditions | Sects. 4–6 |
| `restored_seeds_v5.csv.gz` | the `restored` condition and the extra partial draws `partialNN_s2/_s3` | Sects. 4, 7 |
| `prompts_v6.csv.gz` | model × task × item × {clean, strip} × prompt (`para`, `en`, `hint`) | Sects. 4, 7 |
| `main_14b_v6.csv.gz` | as `main_v4` (+ `restored`) for Qwen2.5-14B, Qwen3-14B, phi-4 | Sect. 5 |
| `natural_v6.csv.gz` | model × ViHSD comment typed without diacritics, raw and restored | Sect. 7 |
| `probe_*.csv.gz`, `freegen_*.csv.gz` | answer-format choice on dev; free-answer check of the validity gate | Sect. 3 |
| `natural_items_v6.csv` | the 452 natural-text items (ids, labels, share of words the restorer changed) | Sect. 7 |
| `validity_*.csv` | the validity gate per (model, task) | Sect. 3 |
| `checks_*.csv`, `key_numbers_*.json` | every automatic check and the numbers the notebooks report | all |

Main columns: `lp0`, `lp1`, … log-probability of each answer letter; `letter_mass` total probability on the letters; `pred_raw` the most probable letter; `pred` the prediction after dividing by the answer prior estimated on clean dev items (the scored answer); `label` the gold class index; `prefill` the answer prefix chosen on dev (empty, `**` or `Đáp án:`); `nll_*` the model's negative log-likelihood of each input field, used in Sect. 6. `labels.csv` maps class indices to answer letters and label names.

Licence: CC BY 4.0.
