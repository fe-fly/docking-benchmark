#!/usr/bin/env python3
"""Automated docking benchmark suite.

Compares UniDock and GNINA docking tools against crystal ligand poses
from known PDB complexes. Uses p2rank for pocket prediction and computes
RMSD of top-1 docked pose vs crystal structure.

Usage:
    python benchmark_docking.py --test-set 1HSG 3PTB 1ATP --tools unidock gnina \
        --output benchmark_results/ --skip-existing
"""

import argparse
import csv
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# Default test set: 10 PDB complexes with known crystal ligand poses
DEFAULT_TEST_SET = [
    "1HSG", "2HHB", "3PTB", "1UBQ", "4DFR",
    "1ATP", "2BEG", "1STP", "4HHB", "1PGB",
]

SUPPORTED_TOOLS = ["unidock", "gnina"]

RCSB_URL_TEMPLATE = "https://files.rcsb.org/download/{pdb_id}.pdb"


# ---------------------------------------------------------------------------
# PDB fetching
# ---------------------------------------------------------------------------

def fetch_pdb(pdb_id: str, output_dir: Path) -> Path:
    """Download a PDB file from RCSB if not already present.

    Returns the path to the downloaded PDB file.
    """
    pdb_id = pdb_id.upper()
    output_path = output_dir / f"{pdb_id}.pdb"
    if output_path.exists():
        logger.info("PDB %s already cached at %s", pdb_id, output_path)
        return output_path

    url = RCSB_URL_TEMPLATE.format(pdb_id=pdb_id)
    logger.info("Fetching %s from %s", pdb_id, url)
    try:
        urllib.request.urlretrieve(url, str(output_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch PDB {pdb_id}: {exc}") from exc
    return output_path


# ---------------------------------------------------------------------------
# Protein / Ligand extraction
# ---------------------------------------------------------------------------

def extract_protein_ligand(
    pdb_path: Path, output_dir: Path
) -> Tuple[Path, Path, Optional[str]]:
    """Split a PDB into protein (ATOM) and ligand (HETATM) files.

    Ignores common solvents/ions (HOH, WAT, SO4, PO4, GOL, EDO, etc.).
    Returns (protein_path, ligand_path, ligand_resname).
    """
    ignore_residues = {
        "HOH", "WAT", "SO4", "PO4", "GOL", "EDO", "ACE", "NME",
        "CL", "NA", "MG", "ZN", "CA", "FE", "MN", "K", "IOD",
        "BR", "FMT", "ACT", "DMS", "BME",
    }

    protein_lines: List[str] = []
    ligand_lines: List[str] = []
    ligand_resname: Optional[str] = None

    with open(pdb_path, "r") as fh:
        for line in fh:
            if line.startswith("ATOM"):
                protein_lines.append(line)
            elif line.startswith("HETATM"):
                resname = line[17:20].strip()
                if resname not in ignore_residues:
                    ligand_lines.append(line)
                    if ligand_resname is None:
                        ligand_resname = resname

    stem = pdb_path.stem
    protein_path = output_dir / f"{stem}_protein.pdb"
    ligand_path = output_dir / f"{stem}_ligand.pdb"

    with open(protein_path, "w") as fh:
        fh.writelines(protein_lines)
        fh.write("END\n")

    with open(ligand_path, "w") as fh:
        fh.writelines(ligand_lines)
        fh.write("END\n")

    return protein_path, ligand_path, ligand_resname


# ---------------------------------------------------------------------------
# P2Rank pocket prediction
# ---------------------------------------------------------------------------

def run_p2rank(pdb_path: Path, output_dir: Path) -> Tuple[float, float, float, float]:
    """Run p2rank pocket prediction and return (center_x, center_y, center_z, size).

    Falls back to ligand centroid if p2rank is unavailable.
    """
    predictions_dir = output_dir / "p2rank_output"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    try:
        cmd = [
            "prank.sh", "predict",
            "-f", str(pdb_path),
            "-o", str(predictions_dir),
        ]
        logger.info("Running p2rank: %s", " ".join(cmd))
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            logger.warning("p2rank failed: %s", result.stderr)
            raise RuntimeError("p2rank failed")

        # Parse the predictions CSV
        csv_path = _find_p2rank_csv(predictions_dir, pdb_path.stem)
        return _parse_p2rank_csv(csv_path)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("p2rank unavailable (%s), falling back to ligand centroid", exc)
        return _ligand_centroid_box(pdb_path, output_dir)


def _find_p2rank_csv(predictions_dir: Path, stem: str) -> Path:
    """Locate the p2rank predictions CSV file."""
    # p2rank outputs to <output_dir>/<stem>.pdb_predictions.csv
    for candidate in predictions_dir.rglob("*predictions.csv"):
        return candidate
    raise FileNotFoundError(
        f"No p2rank predictions CSV found in {predictions_dir}"
    )


def _parse_p2rank_csv(csv_path: Path) -> Tuple[float, float, float, float]:
    """Parse p2rank CSV and return top pocket (cx, cy, cz, size)."""
    with open(csv_path, "r") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            # p2rank CSV columns may have leading spaces
            clean = {k.strip(): v.strip() for k, v in row.items()}
            cx = float(clean["center_x"])
            cy = float(clean["center_y"])
            cz = float(clean["center_z"])
            # Use a default box size of 25 A
            return cx, cy, cz, 25.0
    raise RuntimeError(f"Empty p2rank CSV: {csv_path}")


def _ligand_centroid_box(
    pdb_path: Path, output_dir: Path
) -> Tuple[float, float, float, float]:
    """Compute ligand centroid from HETATM records as fallback pocket center."""
    ignore_residues = {
        "HOH", "WAT", "SO4", "PO4", "GOL", "EDO", "ACE", "NME",
        "CL", "NA", "MG", "ZN", "CA", "FE", "MN", "K",
    }
    coords = []
    with open(pdb_path, "r") as fh:
        for line in fh:
            if line.startswith("HETATM"):
                resname = line[17:20].strip()
                if resname not in ignore_residues:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords.append((x, y, z))
    if not coords:
        logger.warning("No ligand HETATM found, using origin as box center")
        return 0.0, 0.0, 0.0, 30.0

    arr = np.array(coords)
    cx, cy, cz = arr.mean(axis=0)
    span = arr.max(axis=0) - arr.min(axis=0)
    size = max(float(span.max()) + 10.0, 25.0)
    return float(cx), float(cy), float(cz), size


# ---------------------------------------------------------------------------
# Format conversions
# ---------------------------------------------------------------------------

def pdb_to_pdbqt(pdb_path: Path, output_path: Path) -> Path:
    """Convert PDB to PDBQT using Open Babel."""
    cmd = ["obabel", str(pdb_path), "-O", str(output_path), "-xr"]
    logger.info("Converting %s -> %s", pdb_path.name, output_path.name)
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
    return output_path


def pdb_to_sdf(pdb_path: Path, output_path: Path) -> Path:
    """Convert PDB to SDF using Open Babel."""
    cmd = ["obabel", str(pdb_path), "-O", str(output_path)]
    logger.info("Converting %s -> %s", pdb_path.name, output_path.name)
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)
    return output_path


# ---------------------------------------------------------------------------
# Docking: UniDock
# ---------------------------------------------------------------------------

def run_unidock(
    receptor_pdbqt: Path,
    ligand_pdbqt: Path,
    center: Tuple[float, float, float],
    box_size: float,
    output_dir: Path,
    pdb_id: str,
) -> Tuple[Optional[Path], Optional[float]]:
    """Run UniDock and return (pose_path, score)."""
    out_prefix = output_dir / f"{pdb_id}_unidock"
    out_file = Path(f"{out_prefix}_out.pdbqt")

    cmd = [
        "unidock",
        "--receptor", str(receptor_pdbqt),
        "--ligand", str(ligand_pdbqt),
        "--center_x", str(center[0]),
        "--center_y", str(center[1]),
        "--center_z", str(center[2]),
        "--size_x", str(box_size),
        "--size_y", str(box_size),
        "--size_z", str(box_size),
        "--num_modes", "1",
        "--out", str(out_file),
    ]
    logger.info("Running UniDock for %s", pdb_id)
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600,
            env={**os.environ},
        )
        if result.returncode != 0:
            logger.error("UniDock failed for %s: %s", pdb_id, result.stderr)
            return None, None

        score = _parse_vina_score(out_file)
        return out_file, score
    except FileNotFoundError:
        logger.error("UniDock binary not found")
        return None, None
    except subprocess.TimeoutExpired:
        logger.error("UniDock timed out for %s", pdb_id)
        return None, None


def _parse_vina_score(pdbqt_path: Path) -> Optional[float]:
    """Parse the best Vina score from a PDBQT output file."""
    try:
        with open(pdbqt_path, "r") as fh:
            for line in fh:
                if "REMARK VINA RESULT" in line:
                    parts = line.split()
                    return float(parts[3])
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Docking: GNINA
# ---------------------------------------------------------------------------

def run_gnina(
    receptor_pdb: Path,
    ligand_sdf: Path,
    autobox_ligand: Path,
    output_dir: Path,
    pdb_id: str,
) -> Tuple[Optional[Path], Optional[float]]:
    """Run GNINA and return (pose_path, score)."""
    out_file = output_dir / f"{pdb_id}_gnina_out.sdf"

    cmd = [
        "gnina",
        "-r", str(receptor_pdb),
        "-l", str(ligand_sdf),
        "--autobox_ligand", str(autobox_ligand),
        "--num_modes", "1",
        "-o", str(out_file),
    ]
    logger.info("Running GNINA for %s", pdb_id)
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            logger.error("GNINA failed for %s: %s", pdb_id, result.stderr)
            return None, None

        score = _parse_gnina_score(result.stdout)
        return out_file, score
    except FileNotFoundError:
        logger.error("GNINA binary not found")
        return None, None
    except subprocess.TimeoutExpired:
        logger.error("GNINA timed out for %s", pdb_id)
        return None, None


def _parse_gnina_score(stdout: str) -> Optional[float]:
    """Parse the best GNINA CNN score from stdout."""
    for line in stdout.splitlines():
        parts = line.split()
        # GNINA outputs: mode  affinity  intramol  CNN_score  CNN_affinity
        if len(parts) >= 4:
            try:
                mode = int(parts[0])
                if mode == 1:
                    return float(parts[1])  # affinity
            except ValueError:
                continue
    return None


# ---------------------------------------------------------------------------
# RMSD calculation
# ---------------------------------------------------------------------------

def calculate_rmsd(reference_path: Path, pose_path: Path) -> Optional[float]:
    """Calculate RMSD between reference and docked pose.

    Tries RDKit first, then falls back to coordinate-based RMSD.
    """
    try:
        return _rmsd_rdkit(reference_path, pose_path)
    except Exception as exc:
        logger.debug("RDKit RMSD failed (%s), trying coordinate-based", exc)

    try:
        return _rmsd_coordinates(reference_path, pose_path)
    except Exception as exc:
        logger.warning("RMSD calculation failed: %s", exc)
        return None


def _rmsd_rdkit(reference_path: Path, pose_path: Path) -> float:
    """Compute RMSD using RDKit."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    ref_ext = reference_path.suffix.lower()
    pose_ext = pose_path.suffix.lower()

    if ref_ext == ".sdf":
        ref_supplier = Chem.SDMolSupplier(str(reference_path), removeHs=False)
        ref_mol = next(iter(ref_supplier))
    elif ref_ext in (".pdb", ".pdbqt"):
        ref_mol = Chem.MolFromPDBFile(str(reference_path), removeHs=False)
    else:
        ref_mol = Chem.MolFromPDBFile(str(reference_path), removeHs=False)

    if pose_ext == ".sdf":
        pose_supplier = Chem.SDMolSupplier(str(pose_path), removeHs=False)
        pose_mol = next(iter(pose_supplier))
    elif pose_ext in (".pdb", ".pdbqt"):
        pose_mol = Chem.MolFromPDBFile(str(pose_path), removeHs=False)
    else:
        pose_mol = Chem.MolFromPDBFile(str(pose_path), removeHs=False)

    if ref_mol is None or pose_mol is None:
        raise ValueError("Could not parse molecules for RMSD")

    # Try symmetry-corrected RMSD first
    try:
        rmsd = AllChem.GetBestRMS(ref_mol, pose_mol)
        return rmsd
    except Exception:
        pass

    # Fall back to simple coordinate RMSD
    ref_conf = ref_mol.GetConformer()
    pose_conf = pose_mol.GetConformer()
    n_ref = ref_conf.GetNumAtoms()
    n_pose = pose_conf.GetNumAtoms()
    n = min(n_ref, n_pose)

    sum_sq = 0.0
    for i in range(n):
        rp = ref_conf.GetAtomPosition(i)
        pp = pose_conf.GetAtomPosition(i)
        sum_sq += (rp.x - pp.x) ** 2 + (rp.y - pp.y) ** 2 + (rp.z - pp.z) ** 2
    return (sum_sq / n) ** 0.5


def _rmsd_coordinates(reference_path: Path, pose_path: Path) -> float:
    """Compute heavy-atom RMSD from PDB coordinates directly."""
    ref_coords = _extract_coords(reference_path)
    pose_coords = _extract_coords(pose_path)

    n = min(len(ref_coords), len(pose_coords))
    if n == 0:
        raise ValueError("No coordinates found for RMSD calculation")

    ref_arr = np.array(ref_coords[:n])
    pose_arr = np.array(pose_coords[:n])
    diff = ref_arr - pose_arr
    rmsd = np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))
    return float(rmsd)


def _extract_coords(path: Path) -> List[Tuple[float, float, float]]:
    """Extract (x, y, z) coordinates from a PDB/PDBQT file."""
    coords = []
    with open(path, "r") as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append((x, y, z))
    return coords


# ---------------------------------------------------------------------------
# Results aggregation and plotting
# ---------------------------------------------------------------------------

def save_results_csv(
    results: List[Dict], output_path: Path
) -> None:
    """Save benchmark results to CSV."""
    if not results:
        logger.warning("No results to save")
        return

    fieldnames = ["pdb_id", "tool", "rmsd", "score", "pose_file"]
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    logger.info("Results saved to %s", output_path)


def generate_summary(results: List[Dict]) -> Dict:
    """Generate summary statistics per tool."""
    from collections import defaultdict

    tool_rmsds: Dict[str, List[float]] = defaultdict(list)
    for r in results:
        if r.get("rmsd") is not None:
            tool_rmsds[r["tool"]].append(r["rmsd"])

    summary = {}
    for tool, rmsds in tool_rmsds.items():
        arr = np.array(rmsds)
        summary[tool] = {
            "mean_rmsd": float(np.mean(arr)),
            "median_rmsd": float(np.median(arr)),
            "pct_under_2A": float(np.mean(arr < 2.0) * 100),
            "n_successful": len(rmsds),
        }
    return summary


def plot_results(
    results: List[Dict], summary: Dict, output_path: Path
) -> None:
    """Generate a bar chart comparing docking tools."""
    if not summary:
        logger.warning("No summary data to plot")
        return

    tools = sorted(summary.keys())
    mean_rmsds = [summary[t]["mean_rmsd"] for t in tools]
    pct_under_2 = [summary[t]["pct_under_2A"] for t in tools]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Mean RMSD bar chart
    x = np.arange(len(tools))
    bars1 = ax1.bar(x, mean_rmsds, color=["#2196F3", "#FF9800"][:len(tools)])
    ax1.set_xlabel("Docking Tool")
    ax1.set_ylabel("Mean RMSD (A)")
    ax1.set_title("Mean RMSD of Top-1 Pose vs Crystal")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tools)
    ax1.axhline(y=2.0, color="red", linestyle="--", alpha=0.5, label="2A threshold")
    ax1.legend()
    for bar, val in zip(bars1, mean_rmsds):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
            f"{val:.2f}", ha="center", va="bottom", fontsize=10,
        )

    # % poses under 2A
    bars2 = ax2.bar(x, pct_under_2, color=["#2196F3", "#FF9800"][:len(tools)])
    ax2.set_xlabel("Docking Tool")
    ax2.set_ylabel("% Poses < 2A RMSD")
    ax2.set_title("Success Rate (RMSD < 2A)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tools)
    ax2.set_ylim(0, 105)
    for bar, val in zip(bars2, pct_under_2):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{val:.0f}%", ha="center", va="bottom", fontsize=10,
        )

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Plot saved to %s", output_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_benchmark_for_pdb(
    pdb_id: str,
    tools: List[str],
    output_dir: Path,
    skip_existing: bool = False,
) -> List[Dict]:
    """Run the full benchmark pipeline for a single PDB complex."""
    pdb_id = pdb_id.upper()
    pdb_dir = output_dir / pdb_id
    pdb_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # Step 1: Fetch PDB
    pdb_path = fetch_pdb(pdb_id, pdb_dir)

    # Step 2: Extract protein + ligand
    protein_path, ligand_path, lig_resname = extract_protein_ligand(pdb_path, pdb_dir)
    logger.info("%s: ligand resname = %s", pdb_id, lig_resname)

    # Check if ligand was found
    if ligand_path.stat().st_size < 10:
        logger.warning("%s: no ligand found, skipping", pdb_id)
        return results

    # Step 3: P2Rank pocket prediction
    cx, cy, cz, box_size = run_p2rank(pdb_path, pdb_dir)
    logger.info("%s: pocket center = (%.1f, %.1f, %.1f), size = %.1f",
                pdb_id, cx, cy, cz, box_size)

    # Step 4: Run each docking tool
    for tool in tools:
        result_entry = {
            "pdb_id": pdb_id,
            "tool": tool,
            "rmsd": None,
            "score": None,
            "pose_file": "",
        }

        # Check if result already exists
        if skip_existing:
            existing = list(pdb_dir.glob(f"{pdb_id}_{tool}*_out.*"))
            if existing:
                logger.info("%s/%s: skipping (output exists)", pdb_id, tool)
                result_entry["pose_file"] = str(existing[0])
                rmsd = calculate_rmsd(ligand_path, existing[0])
                result_entry["rmsd"] = rmsd
                results.append(result_entry)
                continue

        pose_path = None
        score = None

        if tool == "unidock":
            # Convert to PDBQT
            receptor_pdbqt = pdb_dir / f"{pdb_id}_protein.pdbqt"
            ligand_pdbqt = pdb_dir / f"{pdb_id}_ligand.pdbqt"
            try:
                pdb_to_pdbqt(protein_path, receptor_pdbqt)
                pdb_to_pdbqt(ligand_path, ligand_pdbqt)
            except subprocess.CalledProcessError as exc:
                logger.error("obabel conversion failed for %s: %s", pdb_id, exc)
                results.append(result_entry)
                continue

            pose_path, score = run_unidock(
                receptor_pdbqt, ligand_pdbqt,
                (cx, cy, cz), box_size, pdb_dir, pdb_id,
            )

        elif tool == "gnina":
            # Convert ligand to SDF
            ligand_sdf = pdb_dir / f"{pdb_id}_ligand.sdf"
            try:
                pdb_to_sdf(ligand_path, ligand_sdf)
            except subprocess.CalledProcessError as exc:
                logger.error("obabel conversion failed for %s: %s", pdb_id, exc)
                results.append(result_entry)
                continue

            pose_path, score = run_gnina(
                protein_path, ligand_sdf, ligand_path, pdb_dir, pdb_id,
            )

        if pose_path and pose_path.exists():
            result_entry["pose_file"] = str(pose_path)
            result_entry["score"] = score
            rmsd = calculate_rmsd(ligand_path, pose_path)
            result_entry["rmsd"] = rmsd
            logger.info("%s/%s: RMSD = %s, score = %s",
                        pdb_id, tool, rmsd, score)
        else:
            logger.warning("%s/%s: docking failed, no pose generated", pdb_id, tool)

        results.append(result_entry)

    return results


def run_benchmark(
    test_set: List[str],
    tools: List[str],
    output_dir: Path,
    skip_existing: bool = False,
) -> List[Dict]:
    """Run the full benchmark pipeline for all PDB complexes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: List[Dict] = []

    for pdb_id in test_set:
        logger.info("=" * 60)
        logger.info("Processing %s", pdb_id)
        logger.info("=" * 60)
        try:
            results = run_benchmark_for_pdb(pdb_id, tools, output_dir, skip_existing)
            all_results.extend(results)
        except Exception as exc:
            logger.error("Failed to process %s: %s", pdb_id, exc, exc_info=True)
            for tool in tools:
                all_results.append({
                    "pdb_id": pdb_id,
                    "tool": tool,
                    "rmsd": None,
                    "score": None,
                    "pose_file": "",
                })

    # Save results
    csv_path = output_dir / "benchmark_results.csv"
    save_results_csv(all_results, csv_path)

    # Generate summary
    summary = generate_summary(all_results)
    for tool, stats in summary.items():
        logger.info(
            "%s: mean RMSD = %.2f A, %% < 2A = %.0f%%, n = %d",
            tool, stats["mean_rmsd"], stats["pct_under_2A"], stats["n_successful"],
        )

    # Plot
    plot_path = output_dir / "benchmark_comparison.png"
    plot_results(all_results, summary, plot_path)

    return all_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Automated docking benchmark suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--test-set",
        nargs="+",
        default=DEFAULT_TEST_SET,
        help="PDB IDs to benchmark (default: 10 standard complexes)",
    )
    parser.add_argument(
        "--tools",
        nargs="+",
        choices=SUPPORTED_TOOLS,
        default=SUPPORTED_TOOLS,
        help="Docking tools to compare (default: unidock gnina)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_results"),
        help="Output directory (default: benchmark_results/)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip docking if output files already exist",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Main entry point."""
    args = parse_args(argv)
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    logger.info("Docking Benchmark Suite")
    logger.info("Test set: %s", args.test_set)
    logger.info("Tools: %s", args.tools)
    logger.info("Output: %s", args.output)
    logger.info("Skip existing: %s", args.skip_existing)

    results = run_benchmark(
        test_set=args.test_set,
        tools=args.tools,
        output_dir=args.output,
        skip_existing=args.skip_existing,
    )

    logger.info("Benchmark complete. %d results generated.", len(results))


if __name__ == "__main__":
    main()
