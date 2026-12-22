"""End-to-end smoke test on toy ntuples (CPU, a few seconds): make_toy -> build_dataset -> train ->
export_weights -> evaluate, run through the command-line scripts with the deployed recipe
(configs/deployed_h32i4.yaml) but one epoch. Run: python -m unittest discover -s tests   (from GNNHelixFinder/)
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                       env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, f"{script} failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    return r.stdout


class ToyPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.t = t
        run("make_toy.py", "--out", t / "nt", "--nfiles", 4, "--nevents", 60)
        cfg = ROOT / "configs" / "dp6sw_mix.yaml"
        run("build_dataset.py", str(t / "nt" / "toy_*.root"), "--out", t / "graphs", "--config", cfg)
        run("train.py", t / "graphs", "--out", t / "model", "--config", cfg, "--epochs", 1,
            "--batch-size", 32, "--threads", 1, "--val-regex", "toy_003", "--exclude-regex", "NOMATCH")
        run("export_weights.py", t / "model" / "model.pt", "--out", t / "w.txt", "--config", cfg)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_dataset_recipe(self):
        ds = json.load(open(self.t / "graphs" / "dataset.json"))
        self.assertEqual(ds["graph"]["max_dplane"], 6)
        self.assertEqual(ds["graph"]["feature_set"], "v1")
        self.assertGreater(ds["stats"]["n_graphs"], 0)

    def test_checkpoint(self):
        from gnnhelix.models import load_checkpoint
        model, gcfg, _ = load_checkpoint(str(self.t / "model" / "model.pt"))
        self.assertEqual(model.cfg, dict(kind="in", n_node=14, n_edge=7, hidden=32, n_iter=4, layers=2,
                                         layernorm=True))
        self.assertEqual(gcfg["max_dplane"], 6)
        cfg = json.load(open(self.t / "model" / "config.json"))
        self.assertEqual(cfg["args"]["short_weight"], 3.0)
        self.assertTrue(all("toy_003" in f for f in cfg["val_files"]))

    def test_weights_file(self):
        from gnnhelix.graph import edge_feature_names, node_feature_names
        from gnnhelix.models import load_checkpoint
        lines = open(self.t / "w.txt").read().splitlines()
        self.assertEqual(lines[0], "HELIXML_IN 1")
        model, gcfg, _ = load_checkpoint(str(self.t / "model" / "model.pt"))
        keys = [l.split()[0] for l in lines if not l.startswith("#")]
        self.assertEqual([k for k in keys if k in ("model", "graph", "node_features", "edge_features", "tracking")],
                         ["model", "graph", "node_features", "edge_features", "tracking"])
        self.assertIn("node_features " + " ".join(node_feature_names(gcfg)), lines)
        self.assertIn("edge_features " + " ".join(edge_feature_names(gcfg)), lines)
        self.assertEqual(sum(l.startswith("tensor ") for l in lines), len(model.state_dict()))
        self.assertIn("tracking thr 0.5 node_thr -1.0 min_hits 6 min_frag 3 merge_chi2 12.0 target_sigma 0.0 "
                      "n_gn 3 zphi_sigma_cut 3.0 min_sigma 1.0 outlier_pull 4.0 max_slope 0.02 "
                      "merge_min_used_frac 0.85 merge_target_sigma 100.0", lines)

    def test_evaluate_runs(self):
        out = run("evaluate.py", str(self.t / "nt" / "toy_003.root"), "--model", self.t / "model" / "model.pt",
                  "--out", self.t / "eval", "--merge-chi2", 12)
        self.assertTrue((self.t / "eval" / "summary.json").exists())
        self.assertIn("time clusters", out)


class Units(unittest.TestCase):
    def test_short_weights(self):
        import importlib.util
        import torch
        spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        b = dict(pnh=torch.tensor([5., 20., 0.]), edge_index=torch.tensor([[0, 0, 1], [1, 2, 2]]),
                 y_edge=torch.tensor([0., 0., 0.]))
        we, wn = m.short_weights(b, 3.0, 13)
        self.assertEqual(wn.tolist(), [3.0, 1.0, 1.0])          # only node 0 is a short track
        self.assertEqual(we.tolist(), [3.0, 3.0, 1.0])          # false edges: short if either end is
        self.assertEqual(m.short_weights(b, 1.0, 13), (None, None))


if __name__ == "__main__":
    unittest.main()
