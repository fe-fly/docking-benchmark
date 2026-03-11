"""Tests for the docking benchmark suite."""

import csv
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import benchmark_docking as bm


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir():
    """Provide a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def sample_pdb_content():
    """Minimal PDB content with both ATOM and HETATM records."""
    return (
        "ATOM      1  N   ALA A   1       1.000   2.000   3.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       2.000   3.000   4.000  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1       3.000   4.000   5.000  1.00  0.00           C\n"
        "HETATM    4  C1  LIG B   1      10.000  20.000  30.000  1.00  0.00           C\n"
        "HETATM    5  C2  LIG B   1      11.000  21.000  31.000  1.00  0.00           C\n"
        "HETATM    6  O   HOH C   1      50.000  50.000  50.000  1.00  0.00           O\n"
        "END\n"
    )


@pytest.fixture
def sample_pdb_file(tmp_dir, sample_pdb_content):
    """Write sample PDB to a file and return path."""
    pdb_path = tmp_dir / "TEST.pdb"
    pdb_path.write_text(sample_pdb_content)
    return pdb_path


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

class TestCLIParsing:
    def test_default_args(self):
        args = bm.parse_args([])
        assert args.test_set == bm.DEFAULT_TEST_SET
        assert args.tools == bm.SUPPORTED_TOOLS
        assert args.output == Path("benchmark_results")
        assert args.skip_existing is False

    def test_custom_test_set(self):
        args = bm.parse_args(["--test-set", "1HSG", "3PTB", "1ATP"])
        assert args.test_set == ["1HSG", "3PTB", "1ATP"]

    def test_custom_tools(self):
        args = bm.parse_args(["--tools", "gnina"])
        assert args.tools == ["gnina"]

    def test_custom_output(self):
        args = bm.parse_args(["--output", "/tmp/results"])
        assert args.output == Path("/tmp/results")

    def test_skip_existing_flag(self):
        args = bm.parse_args(["--skip-existing"])
        assert args.skip_existing is True

    def test_verbose_flag(self):
        args = bm.parse_args(["-v"])
        assert args.verbose is True

    def test_full_cli(self):
        args = bm.parse_args([
            "--test-set", "1HSG", "3PTB",
            "--tools", "unidock", "gnina",
            "--output", "my_results/",
            "--skip-existing",
        ])
        assert args.test_set == ["1HSG", "3PTB"]
        assert args.tools == ["unidock", "gnina"]
        assert args.output == Path("my_results/")
        assert args.skip_existing is True


# ---------------------------------------------------------------------------
# PDB fetching
# ---------------------------------------------------------------------------

class TestFetchPDB:
    def test_fetch_pdb_downloads(self, tmp_dir):
        """Test that fetch_pdb calls urlretrieve with the correct URL."""
        with mock.patch("benchmark_docking.urllib.request.urlretrieve") as mock_fetch:
            # Simulate creating the file
            def create_file(url, path):
                Path(path).write_text("ATOM  dummy\nEND\n")

            mock_fetch.side_effect = create_file
            result = bm.fetch_pdb("1HSG", tmp_dir)

            assert result == tmp_dir / "1HSG.pdb"
            mock_fetch.assert_called_once_with(
                "https://files.rcsb.org/download/1HSG.pdb",
                str(tmp_dir / "1HSG.pdb"),
            )

    def test_fetch_pdb_cached(self, tmp_dir):
        """Test that fetch_pdb skips download if file exists."""
        cached = tmp_dir / "1HSG.pdb"
        cached.write_text("ATOM cached\nEND\n")

        with mock.patch("benchmark_docking.urllib.request.urlretrieve") as mock_fetch:
            result = bm.fetch_pdb("1HSG", tmp_dir)
            assert result == cached
            mock_fetch.assert_not_called()

    def test_fetch_pdb_uppercases_id(self, tmp_dir):
        """Test that PDB ID is uppercased."""
        with mock.patch("benchmark_docking.urllib.request.urlretrieve") as mock_fetch:
            mock_fetch.side_effect = lambda url, path: Path(path).write_text("END\n")
            result = bm.fetch_pdb("1hsg", tmp_dir)
            assert "1HSG" in str(result)

    def test_fetch_pdb_failure(self, tmp_dir):
        """Test that fetch_pdb raises on network failure."""
        with mock.patch("benchmark_docking.urllib.request.urlretrieve") as mock_fetch:
            mock_fetch.side_effect = Exception("Network error")
            with pytest.raises(RuntimeError, match="Failed to fetch PDB 1HSG"):
                bm.fetch_pdb("1HSG", tmp_dir)


# ---------------------------------------------------------------------------
# Protein/Ligand extraction
# ---------------------------------------------------------------------------

class TestExtractProteinLigand:
    def test_splits_atom_and_hetatm(self, sample_pdb_file, tmp_dir):
        protein_path, ligand_path, resname = bm.extract_protein_ligand(
            sample_pdb_file, tmp_dir
        )
        assert protein_path.exists()
        assert ligand_path.exists()
        assert resname == "LIG"

        protein_text = protein_path.read_text()
        ligand_text = ligand_path.read_text()

        # Protein should have ATOM lines only
        assert "ATOM" in protein_text
        assert "HETATM" not in protein_text

        # Ligand should have LIG HETATM but not HOH
        assert "LIG" in ligand_text
        assert "HOH" not in ligand_text

    def test_ignores_solvent(self, sample_pdb_file, tmp_dir):
        _, ligand_path, _ = bm.extract_protein_ligand(sample_pdb_file, tmp_dir)
        ligand_text = ligand_path.read_text()
        assert "HOH" not in ligand_text


# ---------------------------------------------------------------------------
# RMSD calculation
# ---------------------------------------------------------------------------

class TestRMSDCalculation:
    def test_rmsd_identical_coordinates(self, tmp_dir):
        """RMSD of identical files should be 0."""
        pdb_content = (
            "HETATM    1  C1  LIG A   1      10.000  20.000  30.000  1.00  0.00           C\n"
            "HETATM    2  C2  LIG A   1      11.000  21.000  31.000  1.00  0.00           C\n"
            "END\n"
        )
        ref = tmp_dir / "ref.pdb"
        pose = tmp_dir / "pose.pdb"
        ref.write_text(pdb_content)
        pose.write_text(pdb_content)

        rmsd = bm._rmsd_coordinates(ref, pose)
        assert rmsd == pytest.approx(0.0, abs=1e-6)

    def test_rmsd_known_displacement(self, tmp_dir):
        """Test RMSD with a known displacement."""
        ref_content = (
            "HETATM    1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
            "END\n"
        )
        # Displace by (1, 0, 0) -> RMSD = 1.0
        pose_content = (
            "HETATM    1  C1  LIG A   1       1.000   0.000   0.000  1.00  0.00           C\n"
            "END\n"
        )
        ref = tmp_dir / "ref.pdb"
        pose = tmp_dir / "pose.pdb"
        ref.write_text(ref_content)
        pose.write_text(pose_content)

        rmsd = bm._rmsd_coordinates(ref, pose)
        assert rmsd == pytest.approx(1.0, abs=1e-6)

    def test_rmsd_two_atoms_known(self, tmp_dir):
        """Test RMSD with two atoms displaced by sqrt(3) each."""
        ref_content = (
            "HETATM    1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
            "HETATM    2  C2  LIG A   1       5.000   5.000   5.000  1.00  0.00           C\n"
            "END\n"
        )
        # Displace each atom by (1, 1, 1) -> each squared distance = 3
        # RMSD = sqrt(mean([3, 3])) = sqrt(3) ~ 1.732
        pose_content = (
            "HETATM    1  C1  LIG A   1       1.000   1.000   1.000  1.00  0.00           C\n"
            "HETATM    2  C2  LIG A   1       6.000   6.000   6.000  1.00  0.00           C\n"
            "END\n"
        )
        ref = tmp_dir / "ref.pdb"
        pose = tmp_dir / "pose.pdb"
        ref.write_text(ref_content)
        pose.write_text(pose_content)

        rmsd = bm._rmsd_coordinates(ref, pose)
        assert rmsd == pytest.approx(np.sqrt(3), abs=1e-6)

    def test_extract_coords(self, tmp_dir):
        """Test coordinate extraction from PDB."""
        content = (
            "HETATM    1  C1  LIG A   1      10.000  20.000  30.000  1.00  0.00           C\n"
            "ATOM      2  CA  ALA A   2       1.000   2.000   3.000  1.00  0.00           C\n"
            "END\n"
        )
        path = tmp_dir / "test.pdb"
        path.write_text(content)

        coords = bm._extract_coords(path)
        assert len(coords) == 2
        assert coords[0] == pytest.approx((10.0, 20.0, 30.0))
        assert coords[1] == pytest.approx((1.0, 2.0, 3.0))


# ---------------------------------------------------------------------------
# Results CSV and summary
# ---------------------------------------------------------------------------

class TestResults:
    def test_save_results_csv(self, tmp_dir):
        """Test CSV output has correct columns."""
        results = [
            {"pdb_id": "1HSG", "tool": "gnina", "rmsd": 1.5, "score": -8.2,
             "pose_file": "/tmp/pose.sdf"},
            {"pdb_id": "1HSG", "tool": "unidock", "rmsd": 2.1, "score": -7.5,
             "pose_file": "/tmp/pose.pdbqt"},
        ]
        csv_path = tmp_dir / "results.csv"
        bm.save_results_csv(results, csv_path)

        assert csv_path.exists()
        with open(csv_path) as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            assert len(rows) == 2
            assert set(reader.fieldnames) == {
                "pdb_id", "tool", "rmsd", "score", "pose_file"
            }
            assert rows[0]["pdb_id"] == "1HSG"
            assert rows[0]["tool"] == "gnina"

    def test_results_columns(self, tmp_dir):
        """Verify the required columns in results."""
        results = [
            {"pdb_id": "3PTB", "tool": "gnina", "rmsd": 0.8, "score": -9.1,
             "pose_file": "p.sdf"},
        ]
        csv_path = tmp_dir / "results.csv"
        bm.save_results_csv(results, csv_path)

        with open(csv_path) as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == ["pdb_id", "tool", "rmsd", "score", "pose_file"]

    def test_generate_summary(self):
        """Test summary statistics generation."""
        results = [
            {"pdb_id": "1HSG", "tool": "gnina", "rmsd": 1.5},
            {"pdb_id": "3PTB", "tool": "gnina", "rmsd": 0.8},
            {"pdb_id": "1HSG", "tool": "unidock", "rmsd": 2.5},
            {"pdb_id": "3PTB", "tool": "unidock", "rmsd": 1.8},
        ]
        summary = bm.generate_summary(results)

        assert "gnina" in summary
        assert "unidock" in summary
        assert summary["gnina"]["mean_rmsd"] == pytest.approx(1.15, abs=0.01)
        assert summary["gnina"]["pct_under_2A"] == pytest.approx(100.0)
        assert summary["unidock"]["mean_rmsd"] == pytest.approx(2.15, abs=0.01)
        assert summary["unidock"]["pct_under_2A"] == pytest.approx(50.0)

    def test_generate_summary_skips_none_rmsd(self):
        """Test that None RMSDs are excluded from summary."""
        results = [
            {"pdb_id": "1HSG", "tool": "gnina", "rmsd": None},
            {"pdb_id": "3PTB", "tool": "gnina", "rmsd": 1.0},
        ]
        summary = bm.generate_summary(results)
        assert summary["gnina"]["n_successful"] == 1
        assert summary["gnina"]["mean_rmsd"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Plotting (smoke test)
# ---------------------------------------------------------------------------

class TestPlotting:
    def test_plot_generates_png(self, tmp_dir):
        """Test that plot_results creates a PNG file."""
        results = [
            {"pdb_id": "1HSG", "tool": "gnina", "rmsd": 1.5},
            {"pdb_id": "1HSG", "tool": "unidock", "rmsd": 2.1},
        ]
        summary = {
            "gnina": {"mean_rmsd": 1.5, "pct_under_2A": 100.0, "n_successful": 1},
            "unidock": {"mean_rmsd": 2.1, "pct_under_2A": 0.0, "n_successful": 1},
        }
        plot_path = tmp_dir / "test_plot.png"
        bm.plot_results(results, summary, plot_path)
        assert plot_path.exists()
        assert plot_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Mock docking calls
# ---------------------------------------------------------------------------

class TestDockingMocks:
    def test_run_unidock_mock(self, tmp_dir):
        """Test UniDock call with mocked subprocess."""
        receptor = tmp_dir / "receptor.pdbqt"
        ligand = tmp_dir / "ligand.pdbqt"
        receptor.write_text("ATOM dummy\nEND\n")
        ligand.write_text("HETATM dummy\nEND\n")

        out_file = tmp_dir / "TEST_unidock_out.pdbqt"
        mock_result = mock.Mock()
        mock_result.returncode = 0

        with mock.patch("benchmark_docking.subprocess.run") as mock_run:
            mock_run.return_value = mock_result
            # Simulate output file creation
            out_file.write_text(
                "REMARK VINA RESULT:    -8.5      0.000      0.000\n"
                "HETATM    1  C1  LIG A   1      10.000  20.000  30.000\n"
                "END\n"
            )
            pose_path, score = bm.run_unidock(
                receptor, ligand, (10.0, 20.0, 30.0), 25.0, tmp_dir, "TEST"
            )

        assert mock_run.called
        assert pose_path == out_file
        assert score == pytest.approx(-8.5)

    def test_run_gnina_mock(self, tmp_dir):
        """Test GNINA call with mocked subprocess."""
        receptor = tmp_dir / "receptor.pdb"
        ligand = tmp_dir / "ligand.sdf"
        autobox = tmp_dir / "autobox.pdb"
        receptor.write_text("ATOM dummy\n")
        ligand.write_text("dummy sdf\n")
        autobox.write_text("HETATM dummy\n")

        out_file = tmp_dir / "TEST_gnina_out.sdf"
        mock_result = mock.Mock()
        mock_result.returncode = 0
        mock_result.stdout = (
            "mode |   affinity | intramol | CNN_score | CNN_affinity\n"
            "-----+------------+----------+-----------+-------------\n"
            "   1       -7.200      0.000      0.850        -6.500\n"
        )

        with mock.patch("benchmark_docking.subprocess.run") as mock_run:
            mock_run.return_value = mock_result
            out_file.write_text("dummy sdf output\n")
            pose_path, score = bm.run_gnina(
                receptor, ligand, autobox, tmp_dir, "TEST"
            )

        assert mock_run.called
        assert pose_path == out_file
        assert score == pytest.approx(-7.2)

    def test_run_unidock_not_found(self, tmp_dir):
        """Test graceful handling when UniDock binary is missing."""
        receptor = tmp_dir / "receptor.pdbqt"
        ligand = tmp_dir / "ligand.pdbqt"
        receptor.write_text("ATOM dummy\n")
        ligand.write_text("HETATM dummy\n")

        with mock.patch("benchmark_docking.subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("unidock not found")
            pose_path, score = bm.run_unidock(
                receptor, ligand, (0, 0, 0), 25.0, tmp_dir, "TEST"
            )
        assert pose_path is None
        assert score is None

    def test_run_gnina_not_found(self, tmp_dir):
        """Test graceful handling when GNINA binary is missing."""
        with mock.patch("benchmark_docking.subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("gnina not found")
            pose_path, score = bm.run_gnina(
                tmp_dir / "r.pdb", tmp_dir / "l.sdf",
                tmp_dir / "a.pdb", tmp_dir, "TEST"
            )
        assert pose_path is None
        assert score is None


# ---------------------------------------------------------------------------
# P2Rank parsing
# ---------------------------------------------------------------------------

class TestP2Rank:
    def test_parse_p2rank_csv(self, tmp_dir):
        """Test parsing of p2rank predictions CSV."""
        csv_content = (
            " name, rank, score, probability, sas_points, surf_atoms,"
            " center_x, center_y, center_z, residue_ids, surf_atom_ids\n"
            " pocket1, 1, 15.2, 0.92, 50, 30,"
            " 12.5, 23.1, 34.7, A_123 A_124, 1 2 3\n"
        )
        csv_path = tmp_dir / "predictions.csv"
        csv_path.write_text(csv_content)

        cx, cy, cz, size = bm._parse_p2rank_csv(csv_path)
        assert cx == pytest.approx(12.5)
        assert cy == pytest.approx(23.1)
        assert cz == pytest.approx(34.7)
        assert size == 25.0

    def test_ligand_centroid_box(self, sample_pdb_file, tmp_dir):
        """Test fallback ligand centroid calculation."""
        cx, cy, cz, size = bm._ligand_centroid_box(sample_pdb_file, tmp_dir)
        # Ligand atoms at (10,20,30) and (11,21,31)
        assert cx == pytest.approx(10.5)
        assert cy == pytest.approx(20.5)
        assert cz == pytest.approx(30.5)
        assert size >= 25.0  # minimum box size


# ---------------------------------------------------------------------------
# Vina/GNINA score parsing
# ---------------------------------------------------------------------------

class TestScoreParsing:
    def test_parse_vina_score(self, tmp_dir):
        pdbqt = tmp_dir / "out.pdbqt"
        pdbqt.write_text(
            "REMARK VINA RESULT:    -9.3      0.000      0.000\n"
            "HETATM    1  C1  LIG A   1      10.000  20.000  30.000\n"
            "END\n"
        )
        score = bm._parse_vina_score(pdbqt)
        assert score == pytest.approx(-9.3)

    def test_parse_gnina_score(self):
        stdout = (
            "mode |   affinity | intramol | CNN_score | CNN_affinity\n"
            "-----+------------+----------+-----------+-------------\n"
            "   1       -6.800      0.000      0.750        -5.900\n"
            "   2       -6.200      0.000      0.700        -5.500\n"
        )
        score = bm._parse_gnina_score(stdout)
        assert score == pytest.approx(-6.8)

    def test_parse_vina_score_empty(self, tmp_dir):
        pdbqt = tmp_dir / "empty.pdbqt"
        pdbqt.write_text("END\n")
        score = bm._parse_vina_score(pdbqt)
        assert score is None
