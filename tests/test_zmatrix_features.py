import mdtraj as md
import numpy as np
import pytest

from common.feature_contract import feature_schema, validate_riteweight_vcn_featurization
from tools.riteweight import assign_clusters_random_centers, standardize_for_clustering
from vcn.zmatrix import get_minimal_internal_coordinates, sincos_column_pairs


def _chain_traj(n_atoms=8, n_frames=40, seed=0):
    rng = np.random.default_rng(seed)
    top = md.Topology(); ch = top.add_chain()
    for i in range(n_atoms):
        top.add_atom("CA", md.element.carbon, top.add_residue("ALA", ch))
    # random-walk chain with ~0.38 nm steps and non-collinear bends
    xyz = np.zeros((n_frames, n_atoms, 3))
    for f in range(n_frames):
        p = np.zeros(3); d = np.array([1.0, 0, 0])
        for i in range(n_atoms):
            xyz[f, i] = p
            v = rng.normal(size=3); v -= v.dot(d) * d; v /= np.linalg.norm(v)
            d = np.cos(1.2) * d + np.sin(1.2) * v; d /= np.linalg.norm(d)
            p = p + 0.38 * d
    return md.Trajectory(xyz, top)


def test_sequential_zmatrix_matches_mdtraj_and_uses_sincos():
    t = _chain_traj()
    n = t.n_atoms
    labels, X = get_minimal_internal_coordinates(t, list(range(1, n + 1)))
    assert X.shape == (t.n_frames, 4 * n - 9) and len(labels) == X.shape[1]
    a = list(range(n))
    np.testing.assert_allclose(X[:, :n - 1], md.compute_distances(t, [(a[i - 1], a[i]) for i in range(1, n)]), atol=1e-6)
    np.testing.assert_allclose(X[:, n - 1:2 * n - 3], md.compute_angles(t, [(a[i - 2], a[i - 1], a[i]) for i in range(2, n)]), atol=1e-6)
    phi = md.compute_dihedrals(t, [(a[i - 3], a[i - 2], a[i - 1], a[i]) for i in range(3, n)])
    pairs = sincos_column_pairs(n)
    assert len(pairs) == n - 3
    for j, (s, c) in enumerate(pairs):
        np.testing.assert_allclose(X[:, s], np.sin(phi[:, j]), atol=1e-6)
        np.testing.assert_allclose(X[:, c], np.cos(phi[:, j]), atol=1e-6)
    assert labels[pairs[0][0]].startswith("SinDihedral_") and labels[pairs[0][1]].startswith("CosDihedral_")


def test_sincos_features_are_continuous_across_pi():
    t = _chain_traj(n_atoms=4, n_frames=2)
    # rotate the last atom about the middle bond so the dihedral goes from +179 to -179 degrees
    b, c = t.xyz[0, 1], t.xyz[0, 2]; axis = (c - b) / np.linalg.norm(c - b)
    phi0 = md.compute_dihedrals(t[:1], [(0, 1, 2, 3)])[0, 0]
    def rot(v, ang):
        return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * axis.dot(v) * (1 - np.cos(ang))
    base = t.xyz[0].copy()
    sign = 1.0
    probe = base.copy(); probe[3] = c + rot(base[3] - c, 0.1)
    if md.compute_dihedrals(md.Trajectory(probe[None], t.topology), [(0, 1, 2, 3)])[0, 0] < phi0:
        sign = -1.0                                           # match mdtraj's dihedral sign convention
    for f, target in enumerate((np.radians(179.0), np.radians(-179.0))):
        t.xyz[f] = base
        t.xyz[f, 3] = c + rot(base[3] - c, sign * (target - phi0))
    raw = md.compute_dihedrals(t, [(0, 1, 2, 3)])[:, 0]
    assert abs(raw[1] - raw[0]) > np.pi                     # raw radians jump
    _, X = get_minimal_internal_coordinates(t, [1, 2, 3, 4])
    assert np.linalg.norm(X[1] - X[0]) < 0.05                # sin/cos features do not


def test_legacy_fixed_anchor_scheme_is_explicit():
    t = _chain_traj()
    _, X = get_minimal_internal_coordinates(t, list(range(1, t.n_atoms + 1)), scheme="fixed_anchor")
    assert X.shape[1] == 3 * t.n_atoms - 6
    assert feature_schema() != feature_schema("fixed_anchor")
    with pytest.raises(ValueError):
        get_minimal_internal_coordinates(t, [1, 2, 3, 4], scheme="bogus")


def test_standardize_keeps_sincos_pairs_circular():
    rng = np.random.default_rng(1)
    phi = rng.uniform(-np.pi, np.pi, 5000)
    X = np.c_[rng.normal(0.4, 0.02, 5000), rng.normal(2.0, 0.3, 5000), np.sin(phi), np.cos(phi)]
    Z = standardize_for_clustering(X, [(2, 3)])
    np.testing.assert_allclose(Z[:, :2].std(0), 1.0, atol=1e-9)
    s = Z[:, 2] - Z[:, 2].mean(); c = Z[:, 3] - Z[:, 3].mean()
    np.testing.assert_allclose(s.var() + c.var(), 1.0, atol=1e-9)
    ratio = (X[:, 2] - X[:, 2].mean()) / np.where(s != 0, s, 1)
    np.testing.assert_allclose(ratio[np.abs(s) > 1e-3], ratio[np.abs(s) > 1e-3][0], rtol=1e-9)
    ratio_c = (X[:, 3] - X[:, 3].mean()) / np.where(c != 0, c, 1)
    np.testing.assert_allclose(ratio_c[np.abs(c) > 1e-3], ratio[np.abs(s) > 1e-3][0], rtol=1e-9)


def test_kdtree_cluster_assignment_matches_dense():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 5))
    lab = assign_clusters_random_centers(X, 40, np.random.default_rng(7))
    C = X[np.random.default_rng(7).choice(len(X), size=40, replace=False)]
    dense = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
    np.testing.assert_array_equal(lab, dense)


def test_transition_counts_and_stationary_solver_match_reference():
    from scipy.linalg import eig
    from tools.riteweight import build_transition_matrix, _perron_left_eigenvector, stationary_distribution
    rng = np.random.default_rng(5)
    k, n = 60, 20000
    s, e, w = rng.integers(0, k, n), rng.integers(0, k, n), rng.random(n)
    T, wI = build_transition_matrix(s, e, w, k)
    T_ref = np.zeros((k, k)); wI_ref = np.zeros(k)
    np.add.at(T_ref, (s, e), w); np.add.at(wI_ref, s, w)
    np.testing.assert_allclose(wI, wI_ref, rtol=1e-12)
    np.testing.assert_allclose(T, T_ref / wI_ref[:, None], rtol=1e-10)
    vals, vecs = eig(T.T)
    v = np.abs(np.real(vecs[:, np.argmin(np.abs(vals - 1))])); v /= v.sum()
    pi = _perron_left_eigenvector(T)
    np.testing.assert_allclose(pi, v, rtol=1e-8)
    np.testing.assert_allclose(pi @ T, pi, atol=1e-12)
    np.testing.assert_allclose(stationary_distribution(T, wI), v, rtol=1e-8)


def test_stationary_distribution_empties_transient_clusters():
    from scipy.linalg import eig
    from tools.riteweight import build_transition_matrix, stationary_distribution
    # 10 segments leave cluster 0 for good; the rest move between 1 and 2.
    s = np.array([0] * 10 + [1] * 20 + [2] * 20)
    e = np.array([1] * 10 + [2] * 20 + [1] * 20)
    T, wI = build_transition_matrix(s, e, np.full(s.size, 1.0 / s.size), 3)
    np.testing.assert_allclose(stationary_distribution(T, wI), [0.0, 0.5, 0.5], atol=1e-12)
    vals, vecs = eig(T.T)
    v = np.abs(np.real(vecs[:, np.argmin(np.abs(vals - 1))]))
    np.testing.assert_allclose(stationary_distribution(T, wI), v / v.sum(), atol=1e-12)


def test_stationary_distribution_ignores_clusters_without_starts_and_splits_closed_classes():
    from tools.riteweight import build_transition_matrix, stationary_distribution
    # Cluster 4 has no segment starts (only an end), so it must not absorb mass.
    # Two closed classes, {1, 2} and {3}; transient cluster 0 sends 3/4 of its
    # mass to {1, 2} and 1/4 to {3}.
    s = np.array([0, 0, 0, 0, 1, 2, 3, 1])
    e = np.array([1, 1, 2, 3, 2, 1, 3, 4])
    w = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=float) / 12.0
    T, wI = build_transition_matrix(s, e, w, 5)
    pi = stationary_distribution(T, wI)
    assert pi[0] == 0.0 and pi[4] == 0.0
    # Class {1, 2}: own mass 6/12 + 3/12 absorbed; class {3}: 2/12 + 1/12.
    assert pi[1] + pi[2] == pytest.approx(0.75)
    assert pi[3] == pytest.approx(0.25)


def test_contract_requires_matching_zmatrix_scheme():
    vcn = {"z_matrix": True, "atomselect": "name CA"}
    rw = {"features": {"mode": "internal_zmat", "internal_zmat": {"atomselect": "name CA"}}}
    validate_riteweight_vcn_featurization(vcn, rw)
    rw_legacy = {"features": {"mode": "internal_zmat", "internal_zmat": {"atomselect": "name CA", "scheme": "fixed_anchor"}}}
    with pytest.raises(ValueError, match="scheme"):
        validate_riteweight_vcn_featurization(vcn, rw_legacy)
    validate_riteweight_vcn_featurization({**vcn, "zmatrix_scheme": "fixed_anchor"}, rw_legacy)
