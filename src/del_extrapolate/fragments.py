"""Fragment loading, NADEL construct splitting, and 3D conformer generation."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
from rdkit.Chem.Scaffolds import MurckoScaffold

DEFAULT_SEED = 1729
CONFORMER_TRIALS = 12
CONFORMER_LIMIT = 3
ENERGY_WINDOW_KCAL = 5.0

STANDARD_LINKER = Chem.MolFromSmarts("[Hg]-[CH](-[N]-[C]=[O])-[CH2]-[N]-[C,S]")
A070_LINKER = Chem.MolFromSmarts("[Hg]-[CH](-[NH2])-[CH2]-[N]-[C]=[O]")
ACYL_NITROGEN = Chem.MolFromSmarts("[C;X3](=[O])-[N]")


def _split_fragments(mol, *atom_pairs):
    cuts = [mol.GetBondBetweenAtoms(*pair).GetIdx() for pair in atom_pairs]
    separated = Chem.FragmentOnBonds(mol, cuts, addDummies=False)
    atom_maps = []
    fragments = Chem.GetMolFrags(separated, asMols=True, fragsMolAtomMapping=atom_maps)
    return list(zip(fragments, atom_maps))


def _fragment_at(fragments, atom_index):
    return next((fragment, atoms) for fragment, atoms in fragments if atom_index in atoms)


def _standard_pair(mol):
    matches = mol.GetSubstructMatches(STANDARD_LINKER)
    if len(matches) != 1:
        return None
    _, center, b_nitrogen, _, _, tail, a_nitrogen, _ = matches[0]
    fragments = _split_fragments(mol, (tail, a_nitrogen), (center, b_nitrogen))
    if len(fragments) != 3:
        return None
    return tuple(
        Chem.MolToSmiles(_fragment_at(fragments, atom)[0])
        for atom in (a_nitrogen, b_nitrogen)
    )


def _recover_a070(mol, known_b):
    matches = mol.GetSubstructMatches(A070_LINKER)
    if len(matches) != 1 or known_b is None:
        return None
    _, _, _, tail, a_nitrogen, _, _ = matches[0]
    parents = set()
    for carbon, _, nitrogen in mol.GetSubstructMatches(ACYL_NITROGEN):
        if nitrogen == a_nitrogen or mol.GetBondBetweenAtoms(carbon, nitrogen).IsInRing():
            continue
        fragments = _split_fragments(mol, (tail, a_nitrogen), (carbon, nitrogen))
        if len(fragments) != 3:
            continue
        b_fragment, b_atoms = _fragment_at(fragments, carbon)
        a_fragment, a_atoms = _fragment_at(fragments, a_nitrogen)
        if nitrogen not in a_atoms or a_nitrogen in b_atoms:
            continue
        capped = Chem.RWMol(b_fragment)
        cap_atom = capped.AddAtom(Chem.Atom("N"))
        capped.AddBond(b_atoms.index(carbon), cap_atom, Chem.BondType.SINGLE)
        Chem.SanitizeMol(capped)
        if Chem.MolToSmiles(capped) == known_b:
            parents.add(Chem.MolToSmiles(a_fragment))
    return next(iter(parents)) if len(parents) == 1 else None


def read_nadel_blocks(source_csv: Path):
    """Extract capped A and B building-block SMILES from a NADEL learning_data CSV."""
    pairs = set()
    structures = defaultdict(Counter)
    a070_rows = []
    with Path(source_csv).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            a_id, b_id = row["Identifier"].split("_")
            if (a_id, b_id) in pairs:
                continue
            pairs.add((a_id, b_id))
            mol = Chem.MolFromSmiles(row["SMILES"])
            if mol is None:
                continue
            pair = _standard_pair(mol)
            if pair is not None:
                structures[a_id][pair[0]] += 1
                structures[b_id][pair[1]] += 1
            else:
                a070_rows.append((a_id, b_id, mol))

    known_b = {
        frag_id: counts.most_common(1)[0][0]
        for frag_id, counts in structures.items()
        if frag_id.startswith("B")
    }
    for a_id, b_id, mol in a070_rows:
        recovered = _recover_a070(mol, known_b.get(b_id))
        if recovered is not None:
            structures[a_id][recovered] += 1

    blocks = {}
    for frag_id, counts in sorted(structures.items()):
        smiles = counts.most_common(1)[0][0]
        blocks[frag_id] = {"pool": frag_id[0], "id": frag_id, "smiles": smiles}
    return blocks


def load_fragment_table(source_csv: Path, pool_col="pool", id_col="fragment_id", smiles_col="smiles"):
    """Load building-block fragments from a generic CSV (pool, fragment_id, smiles)."""
    blocks = {}
    with Path(source_csv).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            frag_id = row[id_col].strip()
            pool = row[pool_col].strip() if pool_col in row and row[pool_col].strip() else frag_id[0]
            smiles = row[smiles_col].strip()
            if frag_id and smiles:
                blocks[frag_id] = {"pool": pool, "id": frag_id, "smiles": smiles}
    return blocks


def embed_stereoisomer(
    isomer,
    *,
    seed=DEFAULT_SEED,
    conformer_trials=CONFORMER_TRIALS,
    conformer_limit=CONFORMER_LIMIT,
    energy_window=ENERGY_WINDOW_KCAL,
    use_timeout=True,
):
    """Sample low-energy 3D conformers with ETKDGv3 and MMFF94/UFF minimization."""
    mol = Chem.AddHs(isomer)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.35
    params.numThreads = 1
    params.maxIterations = 40
    params.timeout = 1 if use_timeout else 0
    AllChem.EmbedMultipleConfs(mol, numConfs=conformer_trials, params=params)
    if not mol.GetNumConformers():
        params.useRandomCoords = True
        params.maxIterations = 120
        params.timeout = 3 if use_timeout else 0
        AllChem.EmbedMultipleConfs(mol, numConfs=3, params=params)
    if not mol.GetNumConformers():
        return []

    for i, conformer in enumerate(mol.GetConformers()):
        conformer.SetId(i)
    conf_ids = range(mol.GetNumConformers())

    if AllChem.MMFFHasAllMoleculeParams(mol):
        forcefield = "MMFF94"
        optimized = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=600)
    elif AllChem.UFFHasAllMoleculeParams(mol):
        forcefield = "UFF"
        optimized = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=600)
    else:
        return []

    converged = sorted(
        (energy, conf_id)
        for conf_id, (status, energy) in zip(conf_ids, optimized)
        if status == 0 and math.isfinite(energy)
    )
    if not converged:
        return []

    heavy = Chem.RemoveHs(mol)
    lowest_energy = converged[0][0]
    records = []
    for energy, conf_id in converged:
        if energy > lowest_energy + energy_window or len(records) == conformer_limit:
            break
        conformer = Chem.Mol(heavy)
        conformer.RemoveAllConformers()
        conformer.AddConformer(heavy.GetConformer(conf_id), assignId=True)
        records.append((conformer, forcefield, energy - lowest_energy))
    return records


def enumerate_stereoisomers(mol, seed=DEFAULT_SEED):
    """Enumerate unassigned stereoisomers deterministically."""
    options = StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=8, rand=seed)
    return sorted(EnumerateStereoisomers(mol, options=options), key=Chem.MolToSmiles)


def build_fragment_conformers(block, saved_poses=None, *, seed=DEFAULT_SEED, use_embed_timeout=True):
    """Build or validate 3D conformers and Murcko scaffold metadata for a building block."""
    smiles = block["smiles"]
    if not smiles:
        return block, []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return block, []
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    isomers = enumerate_stereoisomers(mol, seed=seed)
    if saved_poses is None:
        conformers = [
            record
            for isomer in isomers
            for record in embed_stereoisomer(isomer, seed=seed, use_timeout=use_embed_timeout)
        ]
    else:
        conformers = saved_poses
    entry = dict(
        block,
        conformers=len(conformers),
        stereoisomers=len(isomers),
        scaffold=Chem.MolToSmiles(scaffold, isomericSmiles=False),
        generic_scaffold=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaffold)),
    )
    return entry, conformers


def read_saved_poses(sdf_path: Path):
    """Load precomputed conformers from an annotated SDF file."""
    poses = defaultdict(list)
    for mol in Chem.SDMolSupplier(str(sdf_path)):
        if mol is None or not mol.GetConformer().Is3D():
            raise ValueError(f"Invalid 3D record in {sdf_path}")
        records = poses[mol.GetProp("Fragment")]
        if mol.GetIntProp("Conformer") != len(records) + 1:
            raise ValueError(f"Conformer numbering is not sequential in {sdf_path}")
        ff = mol.GetProp("ForceField") if mol.HasProp("ForceField") else "UNKNOWN"
        rel_e = mol.GetDoubleProp("EnergyAboveIsomerMinimum_kcal_mol") if mol.HasProp("EnergyAboveIsomerMinimum_kcal_mol") else 0.0
        records.append((mol, ff, rel_e))
    return poses


def write_conformers_sdf(entries_and_poses, sdf_path: Path):
    """Write generated fragment conformers with metadata to an SDF file."""
    writer = Chem.SDWriter(str(sdf_path))
    for entry, poses in entries_and_poses:
        for idx, (mol, forcefield, rel_energy) in enumerate(poses, 1):
            out_mol = Chem.Mol(mol)
            out_mol.SetProp("_Name", f"{entry['id']}_conf{idx}")
            out_mol.SetProp("Fragment", entry["id"])
            out_mol.SetProp("Pool", entry["pool"])
            out_mol.SetIntProp("Conformer", idx)
            out_mol.SetProp("ForceField", forcefield)
            out_mol.SetDoubleProp("EnergyAboveIsomerMinimum_kcal_mol", float(rel_energy))
            writer.write(out_mol)
    writer.close()
