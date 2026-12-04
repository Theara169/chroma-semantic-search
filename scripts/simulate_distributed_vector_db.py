import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embedding_service import EmbeddingService
from src.ingestion_service import build_searchable_text, load_products_from_json


class SimulatedShardNode:
    """Represents a single shard replica backed by an isolated ChromaDB collection."""

    def __init__(self, node_id: str, collection: Any):
        self.node_id = node_id
        self.collection = collection
        self.healthy = True

    def upsert(self, ids: list[str], docs: list[str], embeddings: list[list[float]], metas: list[dict]) -> None:
        if not self.healthy:
            raise ConnectionError(f"Node '{self.node_id}' is offline.")
        self.collection.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)

    def query(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        if not self.healthy:
            raise ConnectionError(f"Node '{self.node_id}' is offline.")
        count = self.collection.count()
        if count == 0:
            return []
        res = self.collection.query(query_embeddings=[query_embedding], n_results=min(top_k, count))
        hits = []
        for i, pid in enumerate(res["ids"][0]):
            hits.append(
                {
                    "id": pid,
                    "document": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i],
                    "distance": float(res["distances"][0][i]),
                    "served_by": self.node_id,
                }
            )
        return hits


class DistributedVectorCoordinator:
    """Simulates consistent-hash sharding, replication, load balancing, and failover."""

    def __init__(self, db_dir: Path, num_shards: int = 3, replication_factor: int = 2):
        if num_shards < 1 or replication_factor < 1:
            raise ValueError("num_shards and replication_factor must be >= 1.")
        self.num_shards = num_shards
        self.replication_factor = replication_factor
        self.client = chromadb.PersistentClient(path=str(db_dir))
        self._rr_counter = 0

        self.shards: dict[int, list[SimulatedShardNode]] = {}
        for shard_id in range(num_shards):
            replicas = []
            for rep_idx in range(replication_factor):
                node_id = f"shard_{shard_id}_rep_{rep_idx}"
                col = self.client.get_or_create_collection(
                    name=f"sim_{node_id}",
                    configuration={"hnsw": {"space": "cosine"}},
                )
                replicas.append(SimulatedShardNode(node_id=node_id, collection=col))
            self.shards[shard_id] = replicas

    def route_shard(self, product_id: str) -> int:
        """Deterministic hash partitioning by product ID."""
        digest = hashlib.sha256(product_id.encode("utf-8")).hexdigest()
        return int(digest, 16) % self.num_shards

    def ingest_products(self, products: list[dict], embeddings: list[list[float]]) -> dict[int, int]:
        """Partition products by shard and replicate writes to all replicas (quorum/sync)."""
        per_shard: dict[int, list[tuple[dict, list[float]]]] = {s: [] for s in range(self.num_shards)}
        for product, vec in zip(products, embeddings):
            shard_id = self.route_shard(product["id"])
            per_shard[shard_id].append((product, vec))

        counts: dict[int, int] = {}
        for shard_id, items in per_shard.items():
            counts[shard_id] = len(items)
            if not items:
                continue
            ids = [p["id"] for p, _ in items]
            docs = [build_searchable_text(p) for p, _ in items]
            vecs = [v for _, v in items]
            metas = [{"name": p["name"], "shard_id": shard_id} for p, _ in items]
            for node in self.shards[shard_id]:
                if node.healthy:
                    node.upsert(ids, docs, vecs, metas)
        return counts

    def _pick_healthy_replica(self, shard_id: int) -> SimulatedShardNode:
        """Round-robin load balancing across healthy replicas."""
        replicas = self.shards[shard_id]
        healthy_nodes = [n for n in replicas if n.healthy]
        if not healthy_nodes:
            raise RuntimeError(f"All replicas for shard {shard_id} are offline.")
        node = healthy_nodes[self._rr_counter % len(healthy_nodes)]
        self._rr_counter += 1
        return node

    def scatter_gather_search(self, query_embedding: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        """Fan out query to one healthy replica per shard, then merge global top-K."""
        all_hits: list[dict[str, Any]] = []
        for shard_id in range(self.num_shards):
            node = self._pick_healthy_replica(shard_id)
            all_hits.extend(node.query(query_embedding, top_k=top_k))

        all_hits.sort(key=lambda item: item["distance"])
        return all_hits[:top_k]


def main() -> None:
    es = EmbeddingService()
    products = load_products_from_json()
    docs = [build_searchable_text(p) for p in products]
    embeddings = es.generate_embeddings(docs)
    q_vec = es.generate_embedding("I want a cold coffee with milk")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        coord = DistributedVectorCoordinator(Path(tmp_dir), num_shards=3, replication_factor=2)
        shard_counts = coord.ingest_products(products, embeddings)
        print("\n=== DISTRIBUTED SIMULATION (3 SHARDS, RF=2) ===")
        print("Partitioned product counts per shard:", shard_counts)

        normal_hits = coord.scatter_gather_search(q_vec, top_k=3)
        print("\nNormal scatter-gather top-3:")
        for h in normal_hits:
            print(f"  {h['id']} ({h['metadata']['name']}) dist={h['distance']:.4f} via {h['served_by']}")

        # Simulate primary node failure on shard 0 and shard 1
        coord.shards[0][0].healthy = False
        coord.shards[1][0].healthy = False
        failover_hits = coord.scatter_gather_search(q_vec, top_k=3)
        print("\nAfter primary failure on shard_0 & shard_1 (failover to rep_1):")
        for h in failover_hits:
            print(f"  {h['id']} ({h['metadata']['name']}) dist={h['distance']:.4f} via {h['served_by']}")


if __name__ == "__main__":
    main()
