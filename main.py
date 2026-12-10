from dataset import RecommendationDataset
from lightgcn_sparse import LightGCN


def main():
    dataset = RecommendationDataset()

    print("Users:", dataset.users)
    print("Items:", dataset.items)
    print("Number of interactions:", len(dataset.get_interactions()))

    model = LightGCN(
        dataset=dataset,
        embedding_dim=16,
        num_layers=2,
        learning_rate=0.03,
        reg_lambda=1e-4,
        seed=42,
    )

    print("\nSparse normalized adjacency:")
    print(model.norm_adj.toarray())  # Display only: do not use toarray() in large-scale training.
    print("CSR graph storage:", model.graph_storage_bytes(), "bytes")

    print("\nBPR training:")
    model.train(epochs=300, batch_size=32)

    target = "Target"
    print(f"\nRecommendations for {target}:")
    for item, score in model.recommend(target, top_n=3):
        print(f"  Item {item}: score={score:.6f}")


if __name__ == "__main__":
    main()
