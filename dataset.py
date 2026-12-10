import numpy as np


class RecommendationDataset:
    """Small educational user-item dataset."""

    def __init__(self):
        self.users = ["User1", "User2", "User3", "Target"]
        self.items = ["A", "B", "C", "D"]

        self.interactions = [
            ("User1", "A"), ("User1", "B"), ("User1", "D"),
            ("User2", "A"), ("User2", "B"), ("User2", "C"),
            ("User3", "C"), ("User3", "D"),
            ("Target", "A"), ("Target", "B"),
        ]

        self.user_to_idx = {u: i for i, u in enumerate(self.users)}
        self.item_to_idx = {it: i for i, it in enumerate(self.items)}
        self.num_users = len(self.users)
        self.num_items = len(self.items)

        self.user_pos_items = {u: set() for u in self.users}
        for user, item in self.interactions:
            self.user_pos_items[user].add(item)

    def get_user_positive_items(self, user):
        return self.user_pos_items[user]

    def get_interactions(self):
        return self.interactions
