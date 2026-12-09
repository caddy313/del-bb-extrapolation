"""Stage 1a: Bidirectional 3D shape and pharmacophore overlay scoring within each BB pool."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

from rdkit.Chem import rdShapeAlign

_WORKER_LIBRARY = None


def overlay_conformers(references, probes):
    """Align two conformer ensembles bidirectionally and rank by min(shape, pharm)."""
    best = None
    for (ref_idx, ref_mol), (probe_idx, probe_mol) in product(enumerate(references), enumerate(probes)):
        for ref, probe in ((ref_mol, probe_mol), (probe_mol, ref_mol)):
            ref_shape = rdShapeAlign.PrepareConformer(ref)
            probe_shape = rdShapeAlign.PrepareConformer(probe)
            shape, pharm, _ = rdShapeAlign.AlignShapes(ref_shape, probe_shape, 0.5, 5, 12)
            shape = min(max(float(shape), 0.0), 1.0)
            pharm = min(max(float(pharm), 0.0), 1.0)
            avg_score = (shape + pharm) / 2.0
            candidate = (min(shape, pharm), avg_score, shape, pharm, ref_idx, probe_idx)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    return best


def _init_worker(conformers):
    global _WORKER_LIBRARY
    _WORKER_LIBRARY = conformers


def _score_row(row_idx):
    return [(row_idx, j, overlay_conformers(_WORKER_LIBRARY[row_idx], _WORKER_LIBRARY[j])) for j in range(row_idx)]


def score_intra_pool_pairs(pool_name, entries_and_poses, *, workers=1):
    """Score all unordered pairs (i < j) within a single building-block pool."""
    usable = [(entry, poses) for entry, poses in entries_and_poses if poses]
    entries = [entry for entry, _ in usable]
    conformers = [[mol for mol, _, _ in poses] for _, poses in usable]
    size = len(entries)
    rows = []

    if size < 2:
        return rows

    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(conformers,)) as executor:
            for row_results in executor.map(_score_row, range(size), chunksize=4):
                for i, j, pair in row_results:
                    _, _, shape, pharm, conf_i, conf_j = pair
                    rows.append({
                        "pool": pool_name,
                        "fragment_1": entries[j]["id"],
                        "fragment_2": entries[i]["id"],
                        "shape": shape,
                        "pharmacophore": pharm,
                        "conformer_1": conf_j + 1,
                        "conformer_2": conf_i + 1,
                    })
    else:
        for i in range(size):
            for j in range(i):
                _, _, shape, pharm, conf_i, conf_j = overlay_conformers(conformers[i], conformers[j])
                rows.append({
                    "pool": pool_name,
                    "fragment_1": entries[j]["id"],
                    "fragment_2": entries[i]["id"],
                    "shape": shape,
                    "pharmacophore": pharm,
                    "conformer_1": conf_j + 1,
                    "conformer_2": conf_i + 1,
                })

    return rows
