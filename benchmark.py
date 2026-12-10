"""Dense-vs-CSR storage and multiplication benchmark.

Run: python benchmark.py
The generated data is synthetic and intended for an educational benchmark.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix


def run_case(n_users=1500, n_items=2500, n_interactions=15000, dim=32, seed=7):
    rng = np.random.default_rng(seed)
    total_nodes = n_users + n_items

    users = rng.integers(0, n_users, size=n_interactions)
    items = rng.integers(0, n_items, size=n_interactions) + n_users

    rows = np.concatenate([users, items])
    cols = np.concatenate([items, users])
    values = np.ones(len(rows), dtype=np.float32)

    t0 = time.perf_counter()
    sparse_A = coo_matrix(
        (values, (rows, cols)),
        shape=(total_nodes, total_nodes),
        dtype=np.float32,
    ).tocsr()
    sparse_build_time = time.perf_counter() - t0

    csr_bytes = sparse_A.data.nbytes + sparse_A.indices.nbytes + sparse_A.indptr.nbytes
    dense_bytes = total_nodes * total_nodes * np.dtype(np.float32).itemsize

    embeddings = rng.normal(size=(total_nodes, dim)).astype(np.float32)

    t0 = time.perf_counter()
    sparse_result = sparse_A @ embeddings
    sparse_mult_time = time.perf_counter() - t0

    # Dense allocation is deliberately limited to moderate benchmark sizes.
    dense_A = sparse_A.toarray()
    t0 = time.perf_counter()
    dense_result = dense_A @ embeddings
    dense_mult_time = time.perf_counter() - t0

    max_error = float(np.max(np.abs(sparse_result - dense_result)))

    print(f"Nodes: {total_nodes:,}; edges (undirected entries): {len(rows):,}")
    print(f"CSR storage: {csr_bytes / (1024**2):.3f} MiB")
    print(f"Dense storage: {dense_bytes / (1024**2):.3f} MiB")
    print(f"Storage ratio dense/CSR: {dense_bytes / csr_bytes:.2f}x")
    print(f"CSR construction: {sparse_build_time:.6f} s")
    print(f"CSR multiplication: {sparse_mult_time:.6f} s")
    print(f"Dense multiplication: {dense_mult_time:.6f} s")
    print(f"Maximum output difference: {max_error:.8f}")

    labels = ["CSR sparse", "Dense"]
    storage_mib = [csr_bytes / (1024**2), dense_bytes / (1024**2)]
    times = [sparse_mult_time, dense_mult_time]

    plt.figure()
    plt.bar(labels, storage_mib)
    plt.ylabel("Storage (MiB)")
    plt.title("Adjacency matrix storage: CSR vs dense")
    plt.tight_layout()
    plt.savefig("storage_comparison.png", dpi=160)

    plt.figure()
    plt.bar(labels, times)
    plt.ylabel("One matrix multiplication (seconds)")
    plt.title("Sparse vs dense multiplication (one run)")
    plt.tight_layout()
    plt.savefig("multiplication_time.png", dpi=160)

    with open("benchmark_results.txt", "w", encoding="utf-8") as f:
        f.write(f"Nodes: {total_nodes}\n")
        f.write(f"Undirected adjacency entries: {len(rows)}\n")
        f.write(f"CSR storage bytes: {csr_bytes}\n")
        f.write(f"Dense storage bytes: {dense_bytes}\n")
        f.write(f"CSR multiplication seconds: {sparse_mult_time}\n")
        f.write(f"Dense multiplication seconds: {dense_mult_time}\n")
        f.write(f"Max numerical difference: {max_error}\n")


if __name__ == "__main__":
    run_case()
