from pathlib import Path

import pytest

from scripts.simulate_distributed_vector_db import DistributedVectorCoordinator
from src.performance_benchmark import generate_normalized_vectors


def test_sharding_replication_scatter_gather_and_failover(tmp_path: Path):
    coord = DistributedVectorCoordinator(tmp_path, num_shards=3, replication_factor=2)
    vecs = generate_normalized_vectors(count=9, dim=32, seed=10).tolist()
    products = [
        {
            "id": f"p_{i}",
            "name": f"Product {i}",
            "description": f"Description {i}",
        }
        for i in range(9)
    ]

    counts = coord.ingest_products(products, vecs)
    assert sum(counts.values()) == 9

    baseline = coord.scatter_gather_search(vecs[0], top_k=3)
    assert baseline[0]["id"] == "p_0"

    # Take primary nodes offline -> reads fail over to healthy replicas seamlessly
    for shard_id in range(3):
        coord.shards[shard_id][0].healthy = False

    failover = coord.scatter_gather_search(vecs[0], top_k=3)
    assert [h["id"] for h in failover] == [h["id"] for h in baseline]
    assert all("rep_1" in h["served_by"] for h in failover)

    # If all replicas of a shard go down, scatter-gather raises RuntimeError
    coord.shards[0][1].healthy = False
    with pytest.raises(RuntimeError, match="All replicas for shard 0 are offline"):
        coord.scatter_gather_search(vecs[0], top_k=3)
