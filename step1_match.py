"""Step 1: Intra-pool A/B building-block conformer sampling, 3D shape/pharmacophore matching, and optional quantum electron-density scoring."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from del_extrapolate.electron_density import compute_density_scores, merge_density_scores
from del_extrapolate.fragments import (
    build_fragment_conformers,
    load_fragment_table,
    read_nadel_blocks,
    read_saved_poses,
    write_conformers_sdf,
)
from del_extrapolate.shape_pharm import score_intra_pool_pairs


def run_step1(
    *,
    fragments_csv: Path | None = None,
    nadel_csv: Path | None = None,
    output_dir: Path = Path("outputs/step1"),
    conformers_sdf: Path | None = None,
    workers: int = 4,
    with_density: bool = False,
    xtb_path: str = "xtb",
    critic2_path: str = "critic2",
    density_scores_csv: Path | None = None,
    shape_prefilter: float = 0.85,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if fragments_csv is not None:
        blocks = load_fragment_table(fragments_csv)
    elif nadel_csv is not None:
        blocks = read_nadel_blocks(nadel_csv)
    else:
        raise ValueError("Provide either --fragments-csv or --nadel-csv.")

    saved_poses = read_saved_poses(conformers_sdf) if conformers_sdf else {}
    entries_by_pool = {"A": [], "B": []}
    poses_by_id = {}

    block_list = list(blocks.values())
    if conformers_sdf:
        for block in block_list:
            entry, poses = build_fragment_conformers(block, saved_poses.get(block["id"], []))
            entries_by_pool.setdefault(entry["pool"], []).append((entry, poses))
            poses_by_id[entry["id"]] = poses
    elif workers > 1 and len(block_list) > 8:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for entry, poses in executor.map(build_fragment_conformers, block_list):
                entries_by_pool.setdefault(entry["pool"], []).append((entry, poses))
                poses_by_id[entry["id"]] = poses
    else:
        for block in block_list:
            entry, poses = build_fragment_conformers(block)
            entries_by_pool.setdefault(entry["pool"], []).append((entry, poses))
            poses_by_id[entry["id"]] = poses

    all_entries_and_poses = [item for pool_items in entries_by_pool.values() for item in pool_items]
    write_conformers_sdf(all_entries_and_poses, output_dir / "fragment_conformers.sdf")

    pair_rows = []
    for pool_name in sorted(entries_by_pool):
        pool_items = entries_by_pool[pool_name]
        if len(pool_items) >= 2:
            pair_rows.extend(score_intra_pool_pairs(pool_name, pool_items, workers=workers))

    pairs_df = pd.DataFrame(
        pair_rows,
        columns=["pool", "fragment_1", "fragment_2", "shape", "pharmacophore", "conformer_1", "conformer_2"],
    )

    if with_density:
        pairs_df = compute_density_scores(
            pairs_df,
            poses_by_id,
            xtb_path=xtb_path,
            critic2_path=critic2_path,
            shape_prefilter=shape_prefilter,
            cache_dir=output_dir / "density_cache",
            workers=workers,
        )
    elif density_scores_csv is not None:
        pairs_df = merge_density_scores(pairs_df, density_scores_csv)

    out_csv = output_dir / "bb_pair_scores.csv.gz"
    pairs_df.to_csv(out_csv, index=False, compression="gzip")
    print(f"[Step 1] Scored {len(pairs_df)} intra-pool BB pairs -> {out_csv}")
    return out_csv, pairs_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--fragments-csv", type=Path, help="Generic CSV with columns: pool, fragment_id, smiles")
    src_group.add_argument("--nadel-csv", type=Path, help="NADEL learning_data.csv to split capped A/B fragments")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step1"))
    parser.add_argument("--conformers-sdf", type=Path, default=None, help="Reuse precomputed conformers SDF")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--with-density", action="store_true", help="Compute GFN2-xTB + critic2 electron-density scores")
    parser.add_argument("--xtb-path", default="xtb")
    parser.add_argument("--critic2-path", default="critic2")
    parser.add_argument("--density-scores", type=Path, default=None, help="Merge precomputed density_pair_scores CSV(.gz)")
    parser.add_argument("--shape-prefilter", type=float, default=0.85)
    args = parser.parse_args()

    run_step1(
        fragments_csv=args.fragments_csv,
        nadel_csv=args.nadel_csv,
        output_dir=args.output_dir,
        conformers_sdf=args.conformers_sdf,
        workers=args.workers,
        with_density=args.with_density,
        xtb_path=args.xtb_path,
        critic2_path=args.critic2_path,
        density_scores_csv=args.density_scores,
        shape_prefilter=args.shape_prefilter,
    )


if __name__ == "__main__":
    main()
