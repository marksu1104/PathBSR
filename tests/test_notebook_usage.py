from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_PLOTTING_DEPENDENCIES = all(
    importlib.util.find_spec(name) is not None for name in ("pandas", "matplotlib")
)
if HAS_PLOTTING_DEPENDENCIES:
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/01_best_model_predict.ipynb"


@unittest.skipUnless(HAS_PLOTTING_DEPENDENCIES, "Notebook tests require pandas and matplotlib")
class PredictionNotebookTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pathbsr-notebook-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "pyproject.toml").write_text("[project]\nname = 'notebook-test'\n", encoding="utf-8")
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.displayed = []
        self.namespace = {"display": self.displayed.append}
        self.addCleanup(plt.close, "all")
        path_patch = patch.object(sys, "path", sys.path.copy())
        path_patch.start()
        self.addCleanup(path_patch.stop)
        with patch.object(Path, "cwd", return_value=self.root):
            exec(self.cells[0], self.namespace)

    def execute(self, index):
        exec(self.cells[index], self.namespace)

    def write_result(self, name, contents):
        path = self.root / "results/runs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def test_run_all_without_results_does_not_create_a_plot(self):
        for index in range(1, len(self.cells)):
            self.execute(index)

        self.assertIsNone(self.namespace["final_df"])
        self.assertIsNone(self.namespace["run_df"])
        self.assertIsNone(self.namespace["plot_df"])
        self.assertIsNone(self.namespace["ax"])
        self.assertEqual(plt.get_fignums(), [])

    def test_existing_final_results_are_sorted_and_plotted_as_mrr_times_100(self):
        self.write_result("pathbsr_best_model_test.csv", "dataset,split,mrr\nZ,test,0.2\nA,test,0.125\n")
        self.execute(1)
        self.execute(4)

        ax = self.namespace["ax"]
        self.assertEqual(self.namespace["plot_df"]["dataset"].tolist(), ["A", "Z"])
        self.assertEqual([bar.get_height() for bar in ax.patches], [12.5, 20.0])
        self.assertEqual(ax.get_ylabel(), "MRR (×100)")
        self.assertEqual(self.namespace["final_df"]["mrr"].tolist(), [0.2, 0.125])

    def test_reloading_removed_files_clears_previous_results_and_figure(self):
        final_path = self.write_result("pathbsr_best_model_test.csv", "dataset,split,mrr\nA,test,0.125\n")
        notebook_path = self.write_result("notebook_pathbsr_valid.csv", "dataset,split,mrr\nA,valid,0.2\n")
        for index in range(1, len(self.cells)):
            self.execute(index)
        previous_figure = self.namespace["ax"].figure.number
        self.assertIsNotNone(self.namespace["run_df"])

        final_path.unlink()
        notebook_path.unlink()
        self.execute(1)
        self.execute(3)

        self.assertIsNone(self.namespace["final_df"])
        self.assertIsNone(self.namespace["run_df"])
        self.assertIsNone(self.namespace["plot_df"])
        self.assertIsNone(self.namespace["ax"])
        self.assertFalse(plt.fignum_exists(previous_figure))
        self.execute(4)
        self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
