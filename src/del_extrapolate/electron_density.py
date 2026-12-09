"""Stage 1b: Optional quantum-chemical electron-density similarity (GFN2-xTB + critic2)."""

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import roots_legendre, sph_harm_y

BOHR_PER_ANGSTROM = 1.889726125
GRID_STEP_BOHR = 0.35
RADII = np.arange(0.30, 9.01, 0.30)
MAX_DEGREE = 8
SMOOTH_ANGSTROM = 0.22


def _angular_quadrature():
    cos_polar, weights = roots_legendre(24)
    polar, azimuth = np.meshgrid(np.arccos(cos_polar), np.arange(48) * (2 * np.pi / 48), indexing="ij")
    weights = np.repeat(weights, 48) * (2 * np.pi / 48)
    directions = np.stack(
        (np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)),
        axis=-1,
    ).reshape(-1, 3)
    harmonics = []
    for degree in range(MAX_DEGREE + 1):
        harmonics.append(
            np.stack(
                [weights * sph_harm_y(degree, order, polar.ravel(), azimuth.ravel()).conj()
                 for order in range(-degree, degree + 1)],
                axis=1,
            )
        )
    return RADII[:, None, None] * directions[None, :, :], np.concatenate(harmonics, axis=1)


_SAMPLE_POINTS = None
_ANGULAR_WEIGHTS = None
_TRIANGLE = np.triu_indices(len(RADII))


def _get_quadrature():
    global _SAMPLE_POINTS, _ANGULAR_WEIGHTS
    if _SAMPLE_POINTS is None or _ANGULAR_WEIGHTS is None:
        _SAMPLE_POINTS, _ANGULAR_WEIGHTS = _angular_quadrature()
    return _SAMPLE_POINTS, _ANGULAR_WEIGHTS


def read_cube(path: Path):
    """Parse a Gaussian CUBE electron-density grid."""
    with Path(path).open(encoding="ascii") as stream:
        next(stream)
        next(stream)
        atom_count, *origin = next(stream).split()
        axes = [next(stream).split() for _ in range(3)]
        shape = tuple(int(row[0]) for row in axes)
        transform = np.array([row[1:] for row in axes], dtype=float)
        for _ in range(int(atom_count)):
            next(stream)
        values = np.fromstring(stream.read(), sep=" ")
    if np.any(np.array(shape) <= 0) or len(values) != np.prod(shape) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected cube data in {path}")
    return values.reshape(shape), np.asarray(origin, dtype=float), transform


def density_signature(density, origin, transform):
    """Encode radial correlations of rotationally invariant angular density bands (order 0-8)."""
    sample_points, angular_weights = _get_quadrature()
    density = density.clip(min=0)
    total = density.sum()
    integrated_electrons = float(total * abs(np.linalg.det(transform)))
    if total <= 0:
        raise ValueError("Empty electron-density cube")
    center = np.array([
        np.arange(length) @ density.sum(axis=tuple(j for j in range(3) if j != i)) / total
        for i, length in enumerate(density.shape)
    ])
    inv_transform = np.linalg.inv(transform)
    widths = SMOOTH_ANGSTROM * BOHR_PER_ANGSTROM / np.linalg.norm(transform, axis=1)
    smoothed = gaussian_filter(density, sigma=widths, mode="constant")
    coords = sample_points * BOHR_PER_ANGSTROM @ inv_transform + center
    values = map_coordinates(smoothed, coords.reshape(-1, 3).T, order=1, mode="constant").reshape(coords.shape[:2])
    coefficients = (values @ angular_weights) * RADII[:, None]
    bands = []
    for degree in range(MAX_DEGREE + 1):
        coeffs_l = coefficients[:, degree**2 : (degree + 1) ** 2]
        gram = (coeffs_l @ coeffs_l.conj().T).real[_TRIANGLE]
        band = np.sign(gram) * np.sqrt(np.abs(gram))
        norm = np.linalg.norm(band)
        bands.append(band / norm if norm > 1e-12 else np.zeros_like(band))
    descriptor = np.concatenate(bands)
    return (descriptor / np.linalg.norm(descriptor)).astype(np.float32), integrated_electrons


def _run_checked(command, directory, env, output_path):
    run = subprocess.run(command, cwd=directory, env=env, capture_output=True, timeout=180)
    if run.returncode or not output_path.is_file():
        output = (run.stdout + run.stderr).decode(errors="replace")
        raise RuntimeError(f"{Path(command[0]).name} returned {run.returncode}: {output[-1500:]}")


def compute_xtb_signature(xtb_bin: Path, critic2_bin: Path, env, mol, work_dir: Path):
    """Run GFN2-xTB single-point and critic2 cube evaluation for one conformer."""
    mol_h = Chem.AddHs(mol, addCoords=True)
    (work_dir / "structure.xyz").write_text(Chem.MolToXYZBlock(mol_h), encoding="ascii")
    charge = Chem.GetFormalCharge(mol_h)
    electrons = sum(atom.GetAtomicNum() for atom in mol_h.GetAtoms()) - charge
    _run_checked(
        [str(xtb_bin), "structure.xyz", "--gfn", "2", "--sp", "--chrg", str(charge),
         "--uhf", str(electrons % 2), "--molden", "--parallel", "1", "--norestart"],
        work_dir, env, work_dir / "molden.input",
    )
    positions = mol_h.GetConformer().GetPositions() * BOHR_PER_ANGSTROM
    bounds = np.concatenate((positions.min(axis=0) - 5, positions.max(axis=0) + 5))
    bounds_text = " ".join(f"{b:.6f}" for b in bounds)
    cri = (
        "MOLECULE molden.input\n"
        "LOAD MOLDEN_XTB molden.input\n"
        "UNITS BOHR\n"
        f"CUBE {bounds_text} {GRID_STEP_BOHR} FILE density.cube FIELD 1\n"
    )
    (work_dir / "density.cri").write_text(cri, encoding="ascii")
    cube = work_dir / "density.cube"
    _run_checked([str(critic2_bin), "density.cri"], work_dir, env, cube)
    sig, integrated = density_signature(*read_cube(cube))
    valence = sum(Chem.GetPeriodicTable().GetNOuterElecs(a.GetAtomicNum()) for a in mol_h.GetAtoms()) - charge
    if abs(integrated - valence) / valence >= 0.025:
        raise ValueError(f"Density integral {integrated:.3f} differs from {valence} valence electrons by >= 2.5%")
    return sig


def compute_density_scores(
    pairs_df: pd.DataFrame,
    poses_by_id: dict,
    *,
    xtb_path: str | Path = "xtb",
    critic2_path: str | Path = "critic2",
    shape_prefilter: float = 0.85,
    cache_dir: Path | None = None,
    workers: int = 4,
):
    """Compute GFN2-xTB + critic2 electron-density cosine similarity for shape-passing pairs."""
    xtb_resolved = shutil.which(str(xtb_path)) or (str(xtb_path) if Path(xtb_path).is_file() else None)
    critic2_resolved = shutil.which(str(critic2_path)) or (str(critic2_path) if Path(critic2_path).is_file() else None)
    if not xtb_resolved or not critic2_resolved:
        raise FileNotFoundError(
            "Both 'xtb' and 'critic2' binaries are required to compute electron density. "
            "Pass --density-scores <csv> to merge precomputed scores, or omit --with-density."
        )

    sub = pairs_df[pairs_df["shape"] >= shape_prefilter].copy()
    if sub.empty:
        pairs_df["density_score"] = np.nan
        return pairs_df

    needed = {
        (row.fragment_1, int(row.conformer_1)) for row in sub.itertuples()
    } | {
        (row.fragment_2, int(row.conformer_2)) for row in sub.itertuples()
    }
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    signatures = {}

    def _compute_one(frag_id, conf_idx, scratch):
        key = f"{frag_id}_{conf_idx:02d}"
        if cache_dir is not None:
            cached = Path(cache_dir) / f"{key}.npz"
            if cached.is_file():
                with np.load(cached) as data:
                    return (frag_id, conf_idx), data["signature"]
        mol = poses_by_id[frag_id][conf_idx - 1][0]
        with TemporaryDirectory(prefix=f"{key}_", dir=scratch) as work:
            sig = compute_xtb_signature(Path(xtb_resolved), Path(critic2_resolved), env, mol, Path(work))
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(cache_dir) / f"{key}.npz", signature=sig)
        return (frag_id, conf_idx), sig

    with TemporaryDirectory(prefix="del-density-work-") as scratch, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_compute_one, fid, cid, scratch) for fid, cid in sorted(needed)]
        for fut in as_completed(futures):
            k, sig = fut.result()
            signatures[k] = sig

    scores = []
    for row in pairs_df.itertuples():
        if row.shape < shape_prefilter:
            scores.append(np.nan)
        else:
            v1 = signatures[(row.fragment_1, int(row.conformer_1))]
            v2 = signatures[(row.fragment_2, int(row.conformer_2))]
            scores.append(float(np.clip(np.dot(v1, v2), -1.0, 1.0)))
    pairs_df["density_score"] = scores
    return pairs_df


def merge_density_scores(pairs_df: pd.DataFrame, density_csv: Path) -> pd.DataFrame:
    """Merge precomputed electron-density scores onto shape/pharmacophore pair rows."""
    dp = pd.read_csv(density_csv)
    if "density_score" not in dp.columns:
        raise ValueError(f"Expected 'density_score' column in {density_csv}")

    def _norm_key(df):
        return list(zip(
            df["pool"].astype(str),
            df[["fragment_1", "fragment_2"]].min(axis=1).astype(str),
            df[["fragment_1", "fragment_2"]].max(axis=1).astype(str),
        ))

    left = pairs_df.copy()
    left["_key"] = _norm_key(left)
    right = dp.copy()
    right["_key"] = _norm_key(right)
    right = right.drop_duplicates(subset=["_key"])
    merged = left.drop(columns=["density_score"], errors="ignore").merge(
        right[["_key", "density_score"]], on="_key", how="left"
    )
    return merged.drop(columns=["_key"])
