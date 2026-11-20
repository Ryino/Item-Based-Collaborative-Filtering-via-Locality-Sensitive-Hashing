import os
import zipfile
import urllib.request
from typing import List, Tuple
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold


class MovieLensDataLoader:
    """Downloads, parses, and prepares MovieLens 100K and 1M datasets for CF algorithms."""

    URL_100K = "https" + "://files.grouplens.org/datasets/movielens/ml-100k.zip"
    URL_1M = "https" + "://files.grouplens.org/datasets/movielens/ml-1m.zip"

    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)

    def download_and_extract(self, dataset: str = "100k") -> str:
        if dataset == "100k":
            dataset_path = os.path.join(self.data_dir, "ml-100k")
            zip_path = os.path.join(self.data_dir, "ml-100k.zip")
            url = self.URL_100K
        elif dataset == "1m":
            dataset_path = os.path.join(self.data_dir, "ml-1m")
            zip_path = os.path.join(self.data_dir, "ml-1m.zip")
            url = self.URL_1M
        else:
            raise ValueError(f"Unsupported dataset: {dataset}. Use '100k' or '1m'.")

        if not os.path.exists(dataset_path):
            print(f"Downloading MovieLens {dataset.upper()} dataset...")
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(self.data_dir)
            print(f"MovieLens {dataset.upper()} extraction complete.")
        return dataset_path

    def _read_ratings_df(self, dataset: str = "100k") -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        dataset_path = self.download_and_extract(dataset=dataset)
        if dataset == "100k":
            data_file = os.path.join(dataset_path, "u.data")
            df = pd.read_csv(data_file, sep="\t", names=["user_id", "item_id", "rating", "timestamp"])
        else:
            data_file = os.path.join(dataset_path, "ratings.dat")
            df = pd.read_csv(
                data_file, sep="::", engine="python", names=["user_id", "item_id", "rating", "timestamp"]
            )

        # Factorize to guarantee contiguous 0-based indices (handles gaps in ML-1M item IDs)
        user_ids, unique_users = pd.factorize(df["user_id"], sort=True)
        item_ids, unique_items = pd.factorize(df["item_id"], sort=True)
        ratings = df["rating"].values.astype(np.float32)
        return user_ids, item_ids, ratings, len(unique_users), len(unique_items)

    def load_user_item_matrix(
        self, test_ratio: float = 0.2, seed: int = 42, dataset: str = "100k"
    ) -> Tuple[csr_matrix, csr_matrix, int, int]:
        """Loads MovieLens (100k or 1m) and splits into train and test CSR matrices."""
        user_ids, item_ids, ratings, num_users, num_items = self._read_ratings_df(dataset=dataset)

        rng = np.random.default_rng(seed)
        n_samples = len(ratings)
        shuffled_indices = rng.permutation(n_samples)

        test_size = int(n_samples * test_ratio)
        test_idx = shuffled_indices[:test_size]
        train_idx = shuffled_indices[test_size:]

        train_matrix = csr_matrix(
            (ratings[train_idx], (user_ids[train_idx], item_ids[train_idx])),
            shape=(num_users, num_items),
            dtype=np.float32,
        )
        test_matrix = csr_matrix(
            (ratings[test_idx], (user_ids[test_idx], item_ids[test_idx])),
            shape=(num_users, num_items),
            dtype=np.float32,
        )
        return train_matrix, test_matrix, num_users, num_items

    def load_kfold_splits(
        self, n_splits: int = 5, seed: int = 42, dataset: str = "100k"
    ) -> List[Tuple[csr_matrix, csr_matrix, int, int]]:
        """Generates n_splits cross-validation train/test CSR matrix pairs."""
        user_ids, item_ids, ratings, num_users, num_items = self._read_ratings_df(dataset=dataset)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = []
        for train_idx, test_idx in kf.split(ratings):
            R_tr = csr_matrix(
                (ratings[train_idx], (user_ids[train_idx], item_ids[train_idx])),
                shape=(num_users, num_items),
                dtype=np.float32,
            )
            R_te = csr_matrix(
                (ratings[test_idx], (user_ids[test_idx], item_ids[test_idx])),
                shape=(num_users, num_items),
                dtype=np.float32,
            )
            folds.append((R_tr, R_te, num_users, num_items))
        return folds