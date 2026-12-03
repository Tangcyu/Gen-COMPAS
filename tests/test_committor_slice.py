import pytest

pytest.importorskip("mdtraj")

from common.vcn_slice import (
    committor_projection_plotting_enabled,
)


def test_committor_projection_plotting_is_opt_in():
    assert committor_projection_plotting_enabled({}) is False
    assert committor_projection_plotting_enabled(
        {"plot_committor_projections": True}
    ) is True
    with pytest.raises(TypeError, match="must be true or false"):
        committor_projection_plotting_enabled(
            {"plot_committor_projections": "false"}
        )


def test_cluster_slice_targets_returns_centroid_and_farthest_members():
    import numpy as np
    from common.target_selection import cluster_slice_targets

    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    feats = np.concatenate([c + rng.normal(scale=0.3, size=(20, 2)) for c in centers])
    cand = np.arange(100, 160)
    picked = cluster_slice_targets(cand, feats, n_clusters=3, select_farthest=True)
    assert len(picked) == 6 and len(set(picked)) == 6
    assert set(picked) <= set(cand)
    groups = {(p - 100) // 20 for p in picked}
    assert groups == {0, 1, 2}
    only_centroids = cluster_slice_targets(cand, feats, n_clusters=3, select_farthest=False)
    assert len(only_centroids) == 3


def test_cluster_slice_targets_requires_enough_candidates():
    import numpy as np
    from common.target_selection import cluster_slice_targets

    with pytest.raises(ValueError, match="clusters were requested"):
        cluster_slice_targets(np.arange(3), np.zeros((3, 2)), n_clusters=5)
    assert len(cluster_slice_targets(np.arange(3), np.eye(3), n_clusters=5,
                                     select_farthest=False, require_n_targets=False)) == 3
