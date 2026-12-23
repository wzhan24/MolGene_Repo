"""Collect the finished runs into one table.

    python collate.py --results_dir results --csv results/table.csv

Reads every `*.json` in the directory that looks like a run (has an
`arm` key), skipping ones that have not been scored yet, and writes one row
per run plus a Markdown copy of the same table on stdout for pasting into the
README.
"""
import argparse
import csv
import glob
import json
import os

COLUMNS = [
    ("backbone_adapt", lambda r: r.get("backbone_adapt")),
    ("n_params_trained_m", lambda r: r.get("n_params_trained", 0) / 1e6),
    ("nll_source", lambda r: r.get("training", {}).get("holdout_nll_per_token_source")),
    ("nll_best", lambda r: r.get("training", {}).get("holdout_nll_per_token")),
    ("best_epoch", lambda r: r.get("training", {}).get("best_epoch")),
    ("validity", lambda r: r.get("generation", {}).get("validity")),
    ("uniqueness", lambda r: r.get("generation", {}).get("uniqueness")),
    ("novelty", lambda r: r.get("generation", {}).get("novelty")),
    ("internal_diversity", lambda r: r.get("generation", {}).get("internal_diversity")),
    ("fcd", lambda r: r.get("generation", {}).get("fcd")),
    ("n_scored", lambda r: r.get("condition_following", {}).get("n_scored")),
    ("nmae_hof", lambda r: r.get("condition_following", {}).get("nmae_hof")),
    ("mae_hof", lambda r: r.get("condition_following", {}).get("mae_hof")),
    ("bias_hof", lambda r: r.get("condition_following", {}).get("bias_hof")),
    ("r_hof", lambda r: r.get("condition_following", {}).get("r_hof")),
    ("nmae_density", lambda r: r.get("condition_following", {}).get("nmae_density")),
    ("mae_density", lambda r: r.get("condition_following", {}).get("mae_density")),
    ("bias_density", lambda r: r.get("condition_following", {}).get("bias_density")),
    ("r_density", lambda r: r.get("condition_following", {}).get("r_density")),
    ("nmae_mean", lambda r: r.get("condition_following", {}).get("nmae_mean")),
]


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, "*.json"))):
        with open(path) as f:
            try:
                rec = json.load(f)
            except json.JSONDecodeError:
                continue
        if not isinstance(rec, dict) or "arm" not in rec:
            continue
        if "condition_following" not in rec:
            print(f"[collate] {os.path.basename(path)}: not scored yet "
                  f"(run score_surrogate.py)", flush=True)
        rows.append((os.path.basename(path), rec))

    if not rows:
        print(f"[collate] no run JSONs in {args.results_dir}")
        return

    header = [c[0] for c in COLUMNS]
    table = [[fmt(get(rec)) for _, get in COLUMNS] for _, rec in rows]

    out_csv = args.csv or os.path.join(args.results_dir, "table.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)
    print(f"[collate] {len(rows)} runs -> {out_csv}\n")

    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for r in table:
        print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
