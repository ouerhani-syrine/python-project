import numpy as np
from scipy.sparse import coo_matrix, diags


class LightGCN:
    """
    LightGCN trained with pairwise Bayesian Personalized Ranking (BPR).
    The graph is stored as a SciPy CSR sparse matrix.
    No dense N x N propagation matrix is constructed.
    """

    def __init__(
        self,
        dataset,
        embedding_dim=16,
        num_layers=2,
        learning_rate=0.01,
        reg_lambda=1e-4,
        seed=42,
    ):
        if num_layers < 0:
            raise ValueError("num_layers must be >= 0")

        self.dataset = dataset
        self.num_users = dataset.num_users
        self.num_items = dataset.num_items
        self.num_nodes = self.num_users + self.num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.rng = np.random.default_rng(seed)

        self.norm_adj = self._build_normalized_adjacency()

        # Trainable initial user and item embeddings.
        self.E0 = self.rng.normal(
            loc=0.0, scale=0.1,
            size=(self.num_nodes, embedding_dim)
        ).astype(np.float32)

    def _build_normalized_adjacency(self):
        """Build A_norm = D^(-1/2) A D^(-1/2) directly as CSR."""
        rows, cols = [], []

        for user, item in self.dataset.get_interactions():
            u = self.dataset.user_to_idx[user]
            i = self.num_users + self.dataset.item_to_idx[item]

            # Undirected bipartite edge: user <-> item.
            rows.extend([u, i])
            cols.extend([i, u])

        data = np.ones(len(rows), dtype=np.float32)
        adjacency = coo_matrix(
            (data, (rows, cols)),
            shape=(self.num_nodes, self.num_nodes),
            dtype=np.float32,
        ).tocsr()

        degrees = np.asarray(adjacency.sum(axis=1)).ravel()
        inv_sqrt = np.zeros_like(degrees, dtype=np.float32)
        nonzero = degrees > 0
        inv_sqrt[nonzero] = 1.0 / np.sqrt(degrees[nonzero])

        D_inv_sqrt = diags(inv_sqrt, format="csr")
        normalized = D_inv_sqrt @ adjacency @ D_inv_sqrt
        return normalized.tocsr()

    def propagate(self, return_layers=False):
        """
        Compute E* = mean(E0, A_norm E0, ..., A_norm^K E0).
        Only sparse-dense matrix products are performed.
        """
        layers = [self.E0]
        current = self.E0

        for _ in range(self.num_layers):
            current = self.norm_adj @ current
            layers.append(np.asarray(current, dtype=np.float32))

        final_embeddings = np.mean(np.stack(layers, axis=0), axis=0)

        if return_layers:
            return final_embeddings, layers
        return final_embeddings

    def _sample_triplets(self, batch_size):
        interactions = self.dataset.get_interactions()
        chosen = self.rng.integers(0, len(interactions), size=batch_size)

        users, positives, negatives = [], [], []
        all_items = self.dataset.items

        for index in chosen:
            user, positive_item = interactions[index]
            positive_set = self.dataset.get_user_positive_items(user)
            candidates = [x for x in all_items if x not in positive_set]

            if not candidates:
                continue

            negative_item = self.rng.choice(candidates)
            users.append(self.dataset.user_to_idx[user])
            positives.append(self.num_users + self.dataset.item_to_idx[positive_item])
            negatives.append(self.num_users + self.dataset.item_to_idx[negative_item])

        return (
            np.asarray(users, dtype=np.int64),
            np.asarray(positives, dtype=np.int64),
            np.asarray(negatives, dtype=np.int64),
        )

    @staticmethod
    def _sigmoid_negative(x):
        # Numerically stable sigmoid(-x).
        z = np.clip(x, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(z))

    def train(self, epochs=300, batch_size=32, verbose=True):
        """
        Mini-batch BPR optimization.
        Gradients are back-propagated through the K sparse propagation layers.
        """
        history = []

        for epoch in range(1, epochs + 1):
            users, pos, neg = self._sample_triplets(batch_size)
            if len(users) == 0:
                raise ValueError("No valid training triplets could be sampled.")

            final_emb, _ = self.propagate(return_layers=True)

            u_vec = final_emb[users]
            p_vec = final_emb[pos]
            n_vec = final_emb[neg]

            pos_scores = np.sum(u_vec * p_vec, axis=1)
            neg_scores = np.sum(u_vec * n_vec, axis=1)
            difference = pos_scores - neg_scores

            bpr_loss = float(np.mean(np.logaddexp(0.0, -difference)))

            # L2 regularization on sampled initial embeddings.
            reg_sum = (
                np.sum(self.E0[users] ** 2)
                + np.sum(self.E0[pos] ** 2)
                + np.sum(self.E0[neg] ** 2)
            )
            reg_loss = float(
                self.reg_lambda * reg_sum / (2.0 * len(users))
            )
            total_loss = bpr_loss + reg_loss

            # dL / d(final embeddings)
            coeff = self._sigmoid_negative(difference) / len(users)
            grad_final = np.zeros_like(self.E0)

            np.add.at(grad_final, users, -coeff[:, None] * (p_vec - n_vec))
            np.add.at(grad_final, pos, -coeff[:, None] * u_vec)
            np.add.at(grad_final, neg, coeff[:, None] * u_vec)

            # E* = (I + A + ... + A^K) E0 / (K+1).
            # Since A_norm is symmetric, back-propagation uses A_norm.T.
            grad_initial = grad_final.copy()
            propagated_grad = grad_final.copy()

            for _ in range(self.num_layers):
                propagated_grad = self.norm_adj.T @ propagated_grad
                propagated_grad = np.asarray(propagated_grad, dtype=np.float32)
                grad_initial += propagated_grad

            grad_initial /= (self.num_layers + 1)

            # Add derivative of the sampled L2 regularization term.
            reg_grad = np.zeros_like(self.E0)
            scale = self.reg_lambda / len(users)
            np.add.at(reg_grad, users, scale * self.E0[users])
            np.add.at(reg_grad, pos, scale * self.E0[pos])
            np.add.at(reg_grad, neg, scale * self.E0[neg])

            self.E0 -= self.learning_rate * (grad_initial + reg_grad)

            history.append({
                "epoch": epoch,
                "bpr_loss": bpr_loss,
                "reg_loss": reg_loss,
                "total_loss": total_loss,
            })

            if verbose and (epoch == 1 or epoch % 50 == 0):
                print(
                    f"Epoch {epoch:4d}/{epochs} | "
                    f"BPR={bpr_loss:.6f} | "
                    f"Reg={reg_loss:.6f} | "
                    f"Total={total_loss:.6f}"
                )

        return history

    def score_all_items(self, user):
        user_idx = self.dataset.user_to_idx[user]
        final_emb = self.propagate()
        user_vector = final_emb[user_idx]
        item_vectors = final_emb[self.num_users:]
        return item_vectors @ user_vector

    def recommend(self, user, top_n=3):
        scores = self.score_all_items(user)
        already_seen = self.dataset.get_user_positive_items(user)

        candidates = [
            (item, float(scores[idx]))
            for idx, item in enumerate(self.dataset.items)
            if item not in already_seen
        ]
        candidates.sort(key=lambda pair: pair[1], reverse=True)
        return candidates[:top_n]

    def graph_storage_bytes(self):
        """Actual storage occupied by CSR arrays (data, indices, indptr)."""
        return (
            self.norm_adj.data.nbytes
            + self.norm_adj.indices.nbytes
            + self.norm_adj.indptr.nbytes
        )
