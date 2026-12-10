# Notebooks

Run on Google Colab in order 01 → 06 (see the table in the main README). Every notebook starts with a setup cell that installs what Colab lacks, mounts Google Drive, and sets `ROOT = /content/drive/MyDrive/llm-research`. To run elsewhere, set the environment variable `PILOT_ROOT` to a results folder; `PILOT_SMOKE=1` runs a tiny version with small samples, for testing the code only.

Each step prints what it checked (✅ / ❌). A failed requirement stops the notebook instead of producing wrong numbers. Each notebook ends with an auto-generated `conclusions.md` and `key_numbers.json` in its results folder.
