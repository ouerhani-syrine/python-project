"""Tiny dense reference implementation for correctness/teaching only.

Do not use this implementation for large graphs. It intentionally stores
the adjacency matrix densely so its memory cost can be compared with CSR.
"""
import numpy as np


def dense_normalized_adjacency(dataset):
    n_users = dataset.num_users
    n_items = dataset.num_items
    n = n_users + n_items
    A = np.zeros((n, n), dtype=np.float32)

    for user, item in dataset.get_interactions():
        u = dataset.user_to_idx[user]
        i = n_users + dataset.item_to_idx[item]
        A[u, i] = 1.0
        A[i, u] = 1.0

    degree = A.sum(axis=1)
    inv = np.zeros_like(degree)
    mask = degree > 0
    inv[mask] = 1.0 / np.sqrt(degree[mask])
    return inv[:, None] * A * inv[None, :]


def dense_propagate(norm_adj, initial_embeddings, num_layers):
    layers = [initial_embeddings]
    current = initial_embeddings
    for _ in range(num_layers):
        current = norm_adj @ current
        layers.append(current)
    return np.mean(np.stack(layers), axis=0)
