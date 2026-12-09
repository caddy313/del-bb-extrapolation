"""End-to-end 2-stage DEL pipeline: (1) Intra-pool A/B matching -> (2) Seed extrapolation."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from del_extrapolate.extrapolate import run_extrapolation
from step1_match import run_step1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--fragments-csv", type=Path, help="Generic CSV with columns: pool, fragment_id, smiles")
    src_group.add_argument("--nadel-csv", type=Path, help="NADEL learning_data.csv (used for both Step 1 and Step 2)")
    parser.add_argument("--library-csv", type=Path, default=None, help="Screening CSV (optional if --nadel-csv is provided)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pipeline"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--with-density", action="store_true")
    parser.add_argument("--xtb-path", default="xtb")
    parser.add_argument("--critic2-path", default="critic2")
    parser.add_argument("--density-scores", type=Path, default=None)
    parser.add_argument("--shape-min", type=float, default=0.85)
    parser.add_argument("--pharm-min", type=float, default=0.85)
    parser.add_argument("--density-min", type=float, default=0.90)
    parser.add_argument("--seed-min-read", type=float, default=10.0)
    parser.add_argument("--id-col", default="Identifier")
    parser.add_argument("--a-col", default="A")
    parser.add_argument("--b-col", default="B")
    parser.add_argument("--read-col", default="NSC")
    args = parser.parse_args()

    library_csv = args.library_csv or args.nadel_csv
    if library_csv is None:
        parser.error("--library-csv is required when using --fragments-csv.")

    _, pairs_df = run_step1(
        fragments_csv=args.fragments_csv,
        nadel_csv=args.nadel_csv,
        output_dir=args.output_dir / "step1_matching",
        workers=args.workers,
        with_density=args.with_density,
        xtb_path=args.xtb_path,
        critic2_path=args.critic2_path,
        density_scores_csv=args.density_scores,
        shape_prefilter=args.shape_min,
    )

    lib_df = pd.read_csv(library_csv)
    summary, _, _, _ = run_extrapolation(
        pairs_df,
        lib_df,
        args.output_dir / "step2_extrapolation",
        shape_min=args.shape_min,
        pharm_min=args.pharm_min,
        density_min=args.density_min,
        seed_min_read=args.seed_min_read,
        id_col=args.id_col,
        a_col=args.a_col,
        b_col=args.b_col,
        read_col=args.read_col,
    )
    print("[Pipeline] Complete. Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
