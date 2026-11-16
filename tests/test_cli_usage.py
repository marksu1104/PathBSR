from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CLIUsageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.package_dir = self.root / "site"
        shutil.copytree(
            ROOT / "src" / "pathbsr",
            self.package_dir / "pathbsr",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        self.work_dir = self.root / "work"
        self.work_dir.mkdir()
        self.env = {**os.environ, "PYTHONPATH": str(self.package_dir)}

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "pathbsr.cli", *args],
            cwd=self.work_dir,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_module_help_without_checkout_or_datasets(self):
        completed = self.run_cli("--help")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--data-root", completed.stdout)
        self.assertIn("--dataset", completed.stdout)

    def test_repository_script_help_before_dataset_setup(self):
        checkout = self.root / "checkout"
        shutil.copytree(self.package_dir, checkout / "src")
        (checkout / "scripts").mkdir()
        shutil.copy2(ROOT / "pyproject.toml", checkout / "pyproject.toml")
        script = checkout / "scripts" / "run_pathbsr.py"
        shutil.copy2(ROOT / "scripts" / "run_pathbsr.py", script)
        completed = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=self.work_dir,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--data-root", completed.stdout)

    def test_external_dataset_directory_runs_outside_checkout(self):
        data_root = self.root / "external_data"
        dataset_dir = data_root / "Toy"
        dataset_dir.mkdir(parents=True)
        (dataset_dir / "train.txt").write_text("a\tb\tr\na\tc\ts\n", encoding="utf-8")
        (dataset_dir / "valid.txt").write_text("a\tc\tr\n", encoding="utf-8")
        (dataset_dir / "test.txt").write_text("c\tb\tr\n", encoding="utf-8")
        output = self.root / "output" / "metrics.csv"

        completed = self.run_cli(
            "--dataset", "Toy",
            "--data-root", str(data_root),
            "--split", "valid",
            "--progress-steps", "0",
            "--output", str(output),
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        with output.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["dataset"], "Toy")
        self.assertEqual(rows[0]["split"], "valid")
        self.assertEqual(int(rows[0]["num_queries"]), 2)
        self.assertGreater(float(rows[0]["mrr"]), 0.0)
        self.assertLessEqual(float(rows[0]["mrr"]), 1.0)
        self.assertFalse((self.work_dir / "datasets").exists())


if __name__ == "__main__":
    unittest.main()
