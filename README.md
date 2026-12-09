# DEL Building-Block Matching & Post-Screening Extrapolation

A two-stage, docking-free post-screening framework for DNA-encoded libraries (DELs) that mitigates false negatives by projecting high-read DEL seed signals onto structurally, pharmacophorically, and electronically similar intra-pool building-block (BB) analogs.

## Two-Stage Workflow | 两步流程

1. **Step 1 — Intra-Pool A/B Matching & Scoring (`step1_match.py`)**
   - Loads capped A/B building-block SMILES (or splits NADEL constructs automatically).
   - Generates low-energy 3D conformers (`ETKDGv3` + `MMFF94`/`UFF`).
   - Evaluates all unordered intra-pool pairs (`A–A` and `B–B`) via bidirectional 3D Gaussian **Shape** & **Pharmacophore** overlay (`rdShapeAlign`).
   - Optionally computes rotation-invariant `GFN2-xTB` + `critic2` quantum-chemical **Electron Density** similarity (`--with-density`) or merges precomputed density scores (`--density-scores`).

2. **Step 2 — Post-Screening Extrapolation (`step2_extrapolate.py`)**
   - Filters intra-pool BB pairs using tri-metric cutoffs (default: `Shape > 0.85`, `Pharmacophore > 0.85`, `Density > 0.90`; set `--density-min 0` for 2-metric mode).
   - Enumerates library-valid extrapolation paths from high-read seeds (`NSC >= 10`) across `fixA` (swap B), `fixB` (swap A), and `both` (dual swap).
   - Deduplicates whole-molecule targets in low-read space and exports `qualified_bb_pairs.csv`, `extrapolation_paths.csv`, `rescued_candidates.csv`, and `summary.json`.

---

## Installation

```bash
pip install -r requirements.txt
```

*(Optional for quantum electron-density scoring: install `xtb` and `critic2` and ensure they are on `PATH` or pass `--xtb-path` / `--critic2-path`.)*

---

## Quick Start

### Option A: Run Step 1 and Step 2 separately

**Step 1 (Match & score A/B pools):**
```bash
# Generic fragment CSV (columns: pool, fragment_id, smiles)
python step1_match.py --fragments-csv fragments.csv --output-dir outputs/step1 --workers 4

# Or directly from NADEL learning_data.csv (with optional precomputed or live xTB density)
python step1_match.py --nadel-csv data/NADEL-PARP2/learning_data.csv --output-dir outputs/step1 --workers 8
```

**Step 2 (Extrapolate from high-read seeds):**
```bash
python step2_extrapolate.py \
  --pair-scores outputs/step1/bb_pair_scores.csv.gz \
  --library-csv data/NADEL-PARP2/learning_data.csv \
  --output-dir outputs/step2 \
  --shape-min 0.85 \
  --pharm-min 0.85 \
  --density-min 0.90 \
  --seed-min-read 10
```

### Option B: Run the unified end-to-end pipeline

```bash
python run_pipeline.py \
  --fragments-csv fragments.csv \
  --library-csv library.csv \
  --output-dir outputs/pipeline \
  --shape-min 0.85 \
  --pharm-min 0.85 \
  --density-min 0.90
```

---

## Repository Structure

```text
del-bb-extrapolation/
├── step1_match.py                  # Stage 1 CLI: A/B intra-pool matching & scoring
├── step2_extrapolate.py            # Stage 2 CLI: high-read seed extrapolation
├── run_pipeline.py                 # Unified 2-stage CLI runner
├── src/del_extrapolate/
│   ├── fragments.py                # Fragment I/O, NADEL splitting, ETKDGv3 conformers
│   ├── shape_pharm.py              # Bidirectional rdShapeAlign shape & pharmacophore
│   ├── electron_density.py         # GFN2-xTB + critic2 spherical-harmonic density score
│   └── extrapolate.py              # Tri-metric BB filtering & whole-molecule extrapolation
├── tests/test_pipeline.py          # End-to-end unit & CLI tests
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
