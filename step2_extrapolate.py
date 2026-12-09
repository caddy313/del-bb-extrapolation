"""Step 2: Extrapolate high-read DEL seeds onto matching low-read intra-pool analogs."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from del_extrapolate.extrapolate import run_extrapolation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-scores", type=Path, required=True, help="Output bb_pair_scores.csv.gz from Step 1")
    parser.add_argument("--library-csv", type=Path, required=True, help="Screening CSV with Identifier/A/B and NSC/read count")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step2"))
    parser.add_argument("--shape-min", type=float, default=0.85)
    parser.add_argument("--pharm-min", type=float, default=0.85)
    parser.add_argument("--density-min", type=float, default=0.90, help="Set <= 0 to run 2-metric (shape + pharm) mode")
    parser.add_argument("--seed-min-read", type=float, default=10.0)
    parser.add_argument("--id-col", default="Identifier")
    parser.add_argument("--a-col", default="A")
    parser.add_argument("--b-col", default="B")
    parser.add_argument("--read-col", default="NSC")
    parser.add_argument("--modes", nargs="+", default=["fixA", "fixB", "both"], choices=["fixA", "fixB", "both"])
    args = parser.parse_args()

    pair_df = pd.read_csv(args.pair_scores)
    lib_df = pd.read_csv(args.library_csv)
    summary, _, _, _ = run_extrapolation(
        pair_df,
        lib_df,
        args.output_dir,
        shape_min=args.shape_min,
        pharm_min=args.pharm_min,
        density_min=args.density_min,
        seed_min_read=args.seed_min_read,
        id_col=args.id_col,
        a_col=args.a_col,
        b_col=args.b_col,
        read_col=args.read_col,
        modes=tuple(args.modes),
    )
    print("[Step 2] Extrapolation summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
