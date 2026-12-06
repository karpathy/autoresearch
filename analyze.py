"""
Analyze autoresearch results.

Standalone, CLI version of analysis.ipynb. Needs no GPU, only pandas and
matplotlib (both already in pyproject.toml).

Usage:
    uv run analyze.py                        # reads results.tsv, writes progress.png
    uv run analyze.py path/to/results.tsv    # custom input
    uv run analyze.py --no-plot              # text summary only
    uv run analyze.py --top 5                # show only the 5 biggest hits
"""

import argparse
import sys

import pandas as pd

COLUMNS = ["commit", "val_bpb", "memory_gb", "status", "description"]


def load(path):
    """Load results.tsv, tolerating missing file, blank lines and bad numbers."""
    try:
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except FileNotFoundError:
        sys.exit(f"error: {path} not found. Run some experiments first.")
    except pd.errors.EmptyDataError:
        sys.exit(f"error: {path} is empty.")

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"error: {path} is missing columns {missing}. "
                 f"Expected tab-separated: {COLUMNS}")

    df = df[COLUMNS].copy()
    df["val_bpb"] = pd.to_numeric(df["val_bpb"], errors="coerce")
    df["memory_gb"] = pd.to_numeric(df["memory_gb"], errors="coerce")
    df["status"] = df["status"].str.strip().str.upper()
    df["description"] = df["description"].str.strip()
    return df.reset_index(drop=True)


def drop_crashes(df):
    """Drop crashed runs and reset the index, like analysis.ipynb does.

    program.md logs crashes as val_bpb = 0.000000, so they must be removed
    before picking a baseline. Resetting the index keeps experiment numbers
    dense, so the plot x-axis has no gaps where crashes used to be.
    """
    valid = df[(df["status"] != "CRASH") & (df["val_bpb"] > 0)]
    return valid.reset_index(drop=True)


def print_summary(df, valid, top):
    counts = df["status"].value_counts()
    n_keep = int(counts.get("KEEP", 0))
    n_discard = int(counts.get("DISCARD", 0))
    n_crash = int(counts.get("CRASH", 0))
    n_decided = n_keep + n_discard

    print(f"Total experiments: {len(df)}")
    print(f"  keep={n_keep}  discard={n_discard}  crash={n_crash}")
    if n_decided:
        print(f"Keep rate: {n_keep}/{n_decided} = {n_keep / n_decided:.1%}")

    kept = valid[valid["status"] == "KEEP"]
    if valid.empty or kept.empty:
        print("\nNo kept experiments yet, nothing more to summarize.")
        return None, None

    # Baseline = first non-crash run with a real val_bpb (not iloc[0] of raw
    # data, which would be 0 if the very first run crashed).
    baseline = valid.iloc[0]["val_bpb"]
    best_row = kept.loc[kept["val_bpb"].idxmin()]
    gain = baseline - best_row["val_bpb"]

    print(f"\nBaseline val_bpb: {baseline:.6f}  (experiment #{valid.index[0]})")
    print(f"Best val_bpb:     {best_row['val_bpb']:.6f}  (experiment #{best_row.name})")
    print(f"Improvement:      {gain:.6f} ({gain / baseline * 100:.2f}%)")
    print(f"Best change:      {best_row['description']}")

    # Each KEEP builds on the previous KEEP, so delta is vs the previous kept bpb.
    k = kept.copy()
    k["delta"] = k["val_bpb"].shift(1) - k["val_bpb"]
    hits = k.iloc[1:].sort_values("delta", ascending=False)
    if top:
        hits = hits.head(top)

    if not hits.empty:
        print(f"\n{'Rank':>4}  {'Exp#':>5}  {'Delta':>9}  {'BPB':>9}  Description")
        print("-" * 78)
        for rank, (idx, row) in enumerate(hits.iterrows(), 1):
            print(f"{rank:4d}  {idx:5d}  {row['delta']:+.6f}  "
                  f"{row['val_bpb']:.6f}  {row['description']}")

    if df["memory_gb"].gt(0).any():
        print(f"\nPeak memory seen: {df['memory_gb'].max():.1f} GB")

    return baseline, best_row["val_bpb"]


def plot(df, valid, baseline, best, out="progress.png"):
    import matplotlib
    matplotlib.use("Agg")  # works on headless machines
    import matplotlib.pyplot as plt

    near = valid[valid["val_bpb"] <= baseline + 0.0005]
    disc = near[near["status"] == "DISCARD"]
    kept = valid[valid["status"] == "KEEP"]

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.scatter(disc.index, disc["val_bpb"], c="#cccccc", s=12, alpha=0.5,
               zorder=2, label="Discarded")
    ax.scatter(kept.index, kept["val_bpb"], c="#2ecc71", s=50, zorder=4,
               edgecolors="black", linewidths=0.5, label="Kept")
    ax.step(kept.index, kept["val_bpb"].cummin(), where="post",
            color="#27ae60", linewidth=2, alpha=0.7, zorder=3, label="Running best")

    for idx, row in kept.iterrows():
        desc = row["description"]
        desc = desc if len(desc) <= 45 else desc[:42] + "..."
        ax.annotate(desc, (idx, row["val_bpb"]), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color="#1a7a3a", rotation=30,
                    ha="left", va="bottom")

    margin = max((baseline - best) * 0.15, 1e-4)
    ax.set_ylim(best - margin, baseline + margin)
    ax.set_xlabel("Experiment #")
    ax.set_ylabel("Validation BPB (lower is better)")
    ax.set_title(f"Autoresearch Progress: {len(df)} Experiments, "
                 f"{len(kept)} Kept Improvements")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved plot to {out}")


def main():
    p = argparse.ArgumentParser(description="Summarize autoresearch results.tsv")
    p.add_argument("path", nargs="?", default="results.tsv")
    p.add_argument("--no-plot", action="store_true", help="skip progress.png")
    p.add_argument("--top", type=int, default=0, help="only show N biggest hits")
    args = p.parse_args()

    df = load(args.path)
    valid = drop_crashes(df)
    baseline, best = print_summary(df, valid, args.top)
    if baseline is not None and not args.no_plot:
        plot(df, valid, baseline, best)


if __name__ == "__main__":
    main()
