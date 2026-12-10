"""Rebuild the paper's test and dev items, with every noise condition, from the public datasets.

    python scripts/build_items.py --out items/

Writes test_items.csv (1,835 items x 7 conditions, plus the six extra partial draws with
--seeds), dev_items.csv and cleaning_log.csv. Needs internet access to Hugging Face.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vidiac.data import TASKS, build  # noqa: E402
from vidiac.noise import CONDITIONS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="items")
ap.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
ap.add_argument("--seeds", action="store_true", help="add partial25/50/75 seeds 2 and 3 (seed-stability check)")
args = ap.parse_args()

conds = CONDITIONS + ([f"partial{l}_s{k}" for k in (2, 3) for l in (25, 50, 75)] if args.seeds else [])
test, dev, log = build(args.tasks, conds)
os.makedirs(args.out, exist_ok=True)
test[["task", "item_id", "label", "cond", "text", "clean"]].to_csv(f"{args.out}/test_items.csv", index=False)
dev[["task", "item_id", "label", "text"]].to_csv(f"{args.out}/dev_items.csv", index=False)
log.to_csv(f"{args.out}/cleaning_log.csv", index=False)
print(log.to_string(index=False))
print(test.groupby("task").item_id.nunique().to_string())
print(f"wrote {len(test)} test rows and {len(dev)} dev rows to {args.out}/")
