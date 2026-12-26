"""RiteWeight and VCN featurizations can be decoupled and are built in one pass."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mdtraj as md
import numpy as np

from common.config import DEFAULT_CONFIG, deep_merge
from common.feature_contract import validate_riteweight_vcn_featurization
from common.vcn_train import convert_to_zmatrix, load_dcd_trajectories, load_embedded_features
from tools.riteweight import run_riteweight
from tools.tensor_table import load_tensor_features


def _write_data(root):
    topology = md.Topology()
    residue = topology.add_residue("ALA", topology.add_chain())
    for _ in range(6):
        topology.add_atom("CA", md.element.carbon, residue)
    base = np.array([[0, 0, 0], [.15, 0, 0], [.2, .14, 0], [.35, .16, .05],
                     [.4, .3, .12], [.55, .31, .2]], dtype=np.float32)
    md.Trajectory(base[None], topology).save_pdb(str(root / "top.pdb"))
    for index, state in enumerate("AB"):
        job = root / f"job_{state}"
        job.mkdir()
        xyz = base[None] + np.random.default_rng(index).normal(0, 0.01, (12, 6, 3))
        md.Trajectory(xyz.astype(np.float32), topology,
                      unitcell_lengths=np.full((12, 3), 3.0),
                      unitcell_angles=np.full((12, 3), 90.0)).save_dcd(str(job / f"Unbiased.{state}.dcd"))
        cv = np.linspace(index, 1 - index, 12)
        np.savetxt(job / f"Unbiased.{state}.colvars.traj",
                   np.column_stack([np.arange(12), cv, 100 * cv]), header="step CV1 CV2")


def _config(root, out, **features):
    return deep_merge(DEFAULT_CONFIG["RiteWeight"], {
        "folders": [str(root)],
        "io": {"topology": str(root / "top.pdb"), "out": str(out)},
        "features": deep_merge({"cache": {"path": str(out / "features.npz")}}, features),
        "riteweight": {"n_clusters": 3, "n_iter": 5, "lag": 1, "avg_last": 2},
        "committor_labels": {"cvs_to_label": ["CV1", "CV2"], "basin_A": [0.0, 0.0],
                             "basin_B": [1.0, 100.0], "basin_size": [0.2, 20.0]},
        "outputs": {"diffusion": {"atomselect": "all"},
                    "vcn": {"vcn_features": {"internal_zmat": {"atomselect": "name CA"}}}},
    })


class DecoupledFeaturesTest(unittest.TestCase):
    def test_colvars_riteweight_with_structural_vcn_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_data(root)
            vcn = {"z_matrix": True, "atomselect": "name CA"}
            results = {}
            for name, workers in (("serial", 1), ("parallel", 2), ("cached", 1)):
                out = root / ("serial" if name == "cached" else name)
                config = _config(root, out, mode="colvars", num_workers=workers,
                                 colvars={"periodic": ["CV2"]})
                outputs = run_riteweight(config)
                results[name] = load_tensor_features(outputs["vcn_pt"])
                validate_riteweight_vcn_featurization(vcn, config)
            np.testing.assert_array_equal(results["serial"]["values"], results["parallel"]["values"])
            np.testing.assert_array_equal(results["serial"]["values"], results["cached"]["values"])

            # Embedded features equal what VCN computes from the exported DCD.
            out = root / "serial"
            embedded = load_embedded_features(str(out), ["vcn_training.pt"], 2, vcn)
            traj = load_dcd_trajectories(str(out), ["diffusion_training.dcd"],
                                         "diffusion_training.psf", None)
            expected, labels = convert_to_zmatrix(traj, "name CA", [], None, None, False, False)
            self.assertEqual(list(embedded.columns), list(labels))
            np.testing.assert_allclose(embedded.to_numpy(), expected.to_numpy()[::2], atol=1e-4)

            # A different VCN selection falls back to the DCD.
            other = {"atomselect": "index 0 to 4"}
            self.assertIsNone(load_embedded_features(str(out), ["vcn_training.pt"], 1, other))

    def test_shared_features_still_reject_colvars_mode(self):
        config = deep_merge(DEFAULT_CONFIG["RiteWeight"], {"features": {"mode": "colvars"}})
        with self.assertRaises(ValueError):
            validate_riteweight_vcn_featurization(
                {"z_matrix": True, "atomselect": "protein and name CA"}, config)


if __name__ == "__main__":
    unittest.main()
