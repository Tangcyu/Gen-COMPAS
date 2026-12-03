import numpy as np

from common.config import committor_slice_bounds


def select_slice_targets(
    candidate_indices,
    n_targets,
    *,
    require_n_targets,
    q_bounds=None,
):
    """Return the first requested targets from the configured committor slice."""
    candidate_indices = np.asarray(candidate_indices, dtype=int)
    q_min, q_max = q_bounds or committor_slice_bounds()
    if n_targets < 1:
        raise ValueError("VCN.n_targets must be at least 1.")
    if len(candidate_indices) < n_targets:
        if require_n_targets:
            raise ValueError(
                f"Only {len(candidate_indices)} frames lie in the configured "
                f"{q_min:g}--{q_max:g} committor range; "
                f"{n_targets} structural targets were required. Generate more samples."
            )
        return candidate_indices
    return candidate_indices[:n_targets]


def cluster_slice_targets(
    candidate_indices,
    features,
    *,
    n_clusters,
    n_per_cluster=1,
    select_farthest=True,
    random_seed=0,
    require_n_targets=True,
):
    """Cluster the committor-window candidates and keep centroid (and farthest) members.

    ``features`` holds one row per candidate, in the order of ``candidate_indices``.
    Returns generated-frame indices, cluster by cluster: the centroid-nearest
    member(s), then the farthest member when ``select_farthest`` is true.
    """
    from tools.clustering import cluster_and_select_representatives

    candidate_indices = np.asarray(candidate_indices, dtype=int)
    features = np.asarray(features)
    if len(features) != len(candidate_indices):
        raise ValueError("One feature row is required per committor-window candidate.")
    if int(n_clusters) < 1:
        raise ValueError("VCN.slice_clustering.n_clusters must be at least 1.")
    k = int(n_clusters)
    if len(candidate_indices) < k:
        if require_n_targets:
            raise ValueError(
                f"Only {len(candidate_indices)} frames lie in the committor window; "
                f"{k} clusters were requested. Generate more samples."
            )
        k = len(candidate_indices)
    _, local = cluster_and_select_representatives(
        features,
        n_clusters=k,
        n_per_cluster=int(n_per_cluster),
        select_farthest=bool(select_farthest),
        random_seed=int(random_seed),
    )
    return candidate_indices[np.asarray(local, dtype=int)]
