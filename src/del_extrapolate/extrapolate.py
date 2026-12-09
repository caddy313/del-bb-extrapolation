"""Stage 2: Seed-to-analog post-screening extrapolation across intra-pool BB replacements."""

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def run_extrapolation(
    pair_scores_df: pd.DataFrame,
    library_df: pd.DataFrame,
    output_dir: Path,
    *,
    shape_min: float = 0.85,
    pharm_min: float = 0.85,
    density_min: float = 0.90,
    seed_min_read: float = 10.0,
    id_col: str = "Identifier",
    a_col: str = "A",
    b_col: str = "B",
    read_col: str = "NSC",
    modes: tuple = ("fixA", "fixB", "both"),
):
    """Filter BB pairs by tri-metric (or bi-metric) cutoffs and extrapolate from high-read seeds."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lib = library_df.copy()
    if a_col not in lib.columns or b_col not in lib.columns:
        if id_col in lib.columns and lib[id_col].astype(str).str.contains("_").all():
            lib[[a_col, b_col]] = lib[id_col].astype(str).str.split("_", n=1, expand=True)
        else:
            raise ValueError(f"Library table must contain '{a_col}' and '{b_col}' columns (or '{id_col}' as A_B).")

    lib["compound_id"] = lib[a_col].astype(str) + "_" + lib[b_col].astype(str)
    valid_compounds = set(lib["compound_id"])
    read_map = dict(zip(lib["compound_id"], lib[read_col].astype(float)))
    seeds = lib[lib[read_col].astype(float) >= seed_min_read].copy()

    pairs = pair_scores_df.copy()
    use_density = density_min > 0 and "density_score" in pairs.columns and pairs["density_score"].notna().any()

    mask = (pairs["shape"] > shape_min) & (pairs["pharmacophore"] > pharm_min)
    if use_density:
        mask &= pairs["density_score"].fillna(-1.0) > density_min
    qualified = pairs[mask].copy()

    adj = {"A": defaultdict(dict), "B": defaultdict(dict)}
    for row in qualified.itertuples():
        pool = str(row.pool)
        f1, f2 = str(row.fragment_1), str(row.fragment_2)
        metrics = {
            "shape": float(row.shape),
            "pharmacophore": float(row.pharmacophore),
            "density_score": float(row.density_score) if use_density else None,
        }
        if pool in adj:
            adj[pool][f1][f2] = metrics
            adj[pool][f2][f1] = metrics

    path_rows = []
    for seed in seeds.itertuples():
        seed_a = str(getattr(seed, a_col))
        seed_b = str(getattr(seed, b_col))
        seed_id = f"{seed_a}_{seed_b}"
        seed_read = float(getattr(seed, read_col))

        if "fixA" in modes:
            for b2, m in adj["B"].get(seed_b, {}).items():
                target_id = f"{seed_a}_{b2}"
                if target_id in valid_compounds:
                    t_read = read_map[target_id]
                    path_rows.append({
                        "seed_id": seed_id,
                        "seed_read": seed_read,
                        "target_id": target_id,
                        "target_A": seed_a,
                        "target_B": b2,
                        "target_read": t_read,
                        "target_regime": "low_read" if t_read < seed_min_read else "high_read",
                        "mode": "fixA_swapB",
                        "replaced_pool": "B",
                        "replaced_from": seed_b,
                        "replaced_to": b2,
                        "shape": m["shape"],
                        "pharmacophore": m["pharmacophore"],
                        "density_score": m["density_score"],
                    })

        if "fixB" in modes:
            for a2, m in adj["A"].get(seed_a, {}).items():
                target_id = f"{a2}_{seed_b}"
                if target_id in valid_compounds:
                    t_read = read_map[target_id]
                    path_rows.append({
                        "seed_id": seed_id,
                        "seed_read": seed_read,
                        "target_id": target_id,
                        "target_A": a2,
                        "target_B": seed_b,
                        "target_read": t_read,
                        "target_regime": "low_read" if t_read < seed_min_read else "high_read",
                        "mode": "fixB_swapA",
                        "replaced_pool": "A",
                        "replaced_from": seed_a,
                        "replaced_to": a2,
                        "shape": m["shape"],
                        "pharmacophore": m["pharmacophore"],
                        "density_score": m["density_score"],
                    })

        if "both" in modes:
            for a2, ma in adj["A"].get(seed_a, {}).items():
                for b2, mb in adj["B"].get(seed_b, {}).items():
                    target_id = f"{a2}_{b2}"
                    if target_id in valid_compounds:
                        t_read = read_map[target_id]
                        path_rows.append({
                            "seed_id": seed_id,
                            "seed_read": seed_read,
                            "target_id": target_id,
                            "target_A": a2,
                            "target_B": b2,
                            "target_read": t_read,
                            "target_regime": "low_read" if t_read < seed_min_read else "high_read",
                            "mode": "dual_swap",
                            "replaced_pool": "A+B",
                            "replaced_from": f"{seed_a}+{seed_b}",
                            "replaced_to": f"{a2}+{b2}",
                            "shape": min(ma["shape"], mb["shape"]),
                            "pharmacophore": min(ma["pharmacophore"], mb["pharmacophore"]),
                            "density_score": (
                                min(ma["density_score"], mb["density_score"])
                                if use_density else None
                            ),
                        })

    paths_df = pd.DataFrame(path_rows)
    if not paths_df.empty:
        low_df = paths_df[paths_df["target_regime"] == "low_read"].copy()
        sort_cols = ["target_read", "seed_read"]
        rescued_df = (
            low_df.sort_values(sort_cols, ascending=[True, False])
            .groupby("target_id", as_index=False)
            .agg(
                target_A=("target_A", "first"),
                target_B=("target_B", "first"),
                target_read=("target_read", "first"),
                supporting_paths=("seed_id", "count"),
                best_seed_id=("seed_id", "first"),
                best_seed_read=("seed_read", "first"),
                modes=("mode", lambda s: ";".join(sorted(set(s)))),
                max_shape=("shape", "max"),
                max_pharmacophore=("pharmacophore", "max"),
                max_density_score=("density_score", "max") if use_density else ("shape", lambda s: None),
            )
            .sort_values(["supporting_paths", "best_seed_read"], ascending=[False, False])
        )
    else:
        rescued_df = pd.DataFrame(
            columns=["target_id", "target_A", "target_B", "target_read", "supporting_paths",
                     "best_seed_id", "best_seed_read", "modes", "max_shape", "max_pharmacophore", "max_density_score"]
        )

    qualified.to_csv(output_dir / "qualified_bb_pairs.csv", index=False)
    paths_df.to_csv(output_dir / "extrapolation_paths.csv", index=False)
    rescued_df.to_csv(output_dir / "rescued_candidates.csv", index=False)

    summary = {
        "cutoffs": {
            "shape_min": shape_min,
            "pharm_min": pharm_min,
            "density_min": density_min if use_density else None,
            "seed_min_read": seed_min_read,
        },
        "library_compounds": int(len(lib)),
        "high_read_seeds": int(len(seeds)),
        "qualified_bb_pairs": {
            "pool_A": int((qualified["pool"] == "A").sum()) if not qualified.empty else 0,
            "pool_B": int((qualified["pool"] == "B").sum()) if not qualified.empty else 0,
            "total": int(len(qualified)),
        },
        "total_extrapolation_paths": int(len(paths_df)),
        "low_read_extrapolation_paths": int((paths_df["target_regime"] == "low_read").sum()) if not paths_df.empty else 0,
        "deduplicated_low_read_candidates": int(len(rescued_df)),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, qualified, paths_df, rescued_df
