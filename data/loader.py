import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader as TorchDataLoader
import warnings

warnings.filterwarnings("ignore")

UNSW_CATEGORICAL = ["proto", "service", "state"]
UNSW_DROP_COLS = ["id", "attack_cat", "label"]
CICIDS_LABEL_COL = "Label"


class NetworkTrafficDataset(Dataset):
    def __init__(self, data, labels=None):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels) if labels is not None else None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.data[idx], self.labels[idx]
        return self.data[idx]


class UNSWDataLoader:
    """
    Loads and preprocesses the UNSW-NB15 dataset.

    Preprocessing pipeline:
      1. Label encode categorical columns (proto, service, state)
      2. Log1p scaling on numerical columns (clip negatives to 0 first)
      3. Correlation filter: drop one feature from pairs with r > 0.95
      4. Min-Max normalization to [0, 1]
      5. 70 / 15 / 15 stratified split
      6. Training set: normal traffic only (label == 0)
    """

    def __init__(self, data_path: str, batch_size: int = 256, random_state: int = 42):
        self.data_path = data_path
        self.batch_size = batch_size
        self.random_state = random_state

        self.scaler = MinMaxScaler()
        self.label_encoders: dict = {}
        self.feature_names: list = []
        self.dropped_features: list = []
        self.input_dim: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self):
        """
        Returns
        -------
        train_loader, val_loader, test_loader, data_info : dict
            data_info keys: train_normal, X_train, y_train, X_val, y_val,
                            X_test, y_test, attack_cats_test,
                            feature_names, input_dim
        """
        raw_df = self._load_raw_files()
        features, labels, attack_cats = self._preprocess(raw_df)

        # 70 / 15 / 15 split (stratified by binary label)
        idx = np.arange(len(features))
        idx_train, idx_temp, y_train, y_temp = train_test_split(
            idx, labels, test_size=0.30, random_state=self.random_state, stratify=labels
        )
        idx_val, idx_test, y_val, y_test = train_test_split(
            idx_temp, y_temp, test_size=0.50, random_state=self.random_state, stratify=y_temp
        )

        X_train = features[idx_train]
        X_val = features[idx_val]
        X_test = features[idx_test]
        attack_cats_test = attack_cats[idx_test]

        # Training uses only normal traffic (unsupervised anomaly detection)
        X_train_normal = X_train[y_train == 0]

        print(f"Train  (normal only) : {X_train_normal.shape[0]:>7,} samples")
        print(f"Validation           : {X_val.shape[0]:>7,} samples  ({y_val.sum():,} attacks)")
        print(f"Test                 : {X_test.shape[0]:>7,} samples  ({y_test.sum():,} attacks)")

        # Persist for downstream use
        self.X_train_normal = X_train_normal
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.X_test = X_test
        self.y_test = y_test
        self.attack_cats_test = attack_cats_test

        train_loader = TorchDataLoader(
            NetworkTrafficDataset(X_train_normal),
            batch_size=self.batch_size, shuffle=True, num_workers=0,
        )
        val_loader = TorchDataLoader(
            NetworkTrafficDataset(X_val, y_val),
            batch_size=self.batch_size, shuffle=False, num_workers=0,
        )
        test_loader = TorchDataLoader(
            NetworkTrafficDataset(X_test, y_test),
            batch_size=self.batch_size, shuffle=False, num_workers=0,
        )

        data_info = {
            "train_normal": X_train_normal,
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "attack_cats_test": attack_cats_test,
            "feature_names": self.feature_names,
            "input_dim": self.input_dim,
        }
        return train_loader, val_loader, test_loader, data_info

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Undo Min-Max scaling (returns log1p-transformed values)."""
        return self.scaler.inverse_transform(data)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_raw_files(self) -> pd.DataFrame:
        train_file = os.path.join(self.data_path, "UNSW_NB15_training-set.csv")
        test_file = os.path.join(self.data_path, "UNSW_NB15_testing-set.csv")

        if not os.path.exists(train_file):
            raise FileNotFoundError(
                f"UNSW-NB15 training file not found: {train_file}\n"
                "Download from: https://research.unsw.edu.au/projects/unsw-nb15-dataset\n"
                f"and place 'UNSW_NB15_training-set.csv' inside '{self.data_path}'"
            )
        if not os.path.exists(test_file):
            raise FileNotFoundError(
                f"UNSW-NB15 testing file not found: {test_file}\n"
                "Download from: https://research.unsw.edu.au/projects/unsw-nb15-dataset\n"
                f"and place 'UNSW_NB15_testing-set.csv' inside '{self.data_path}'"
            )

        df_train = pd.read_csv(train_file, low_memory=False)
        df_test = pd.read_csv(test_file, low_memory=False)
        combined = pd.concat([df_train, df_test], ignore_index=True)
        print(f"Loaded UNSW-NB15 — total rows: {len(combined):,}")
        return combined

    def _preprocess(self, df: pd.DataFrame):
        if "label" not in df.columns:
            raise ValueError(
                f"Expected 'label' column not found. Available columns: {df.columns.tolist()}"
            )

        labels = df["label"].values.astype(int)
        attack_cats = (
            df["attack_cat"].fillna("Normal").values
            if "attack_cat" in df.columns
            else np.array(["Unknown"] * len(df))
        )
        # Normalise attack category strings
        attack_cats = np.array(
            [str(c).strip() if str(c).strip() != "" else "Normal" for c in attack_cats]
        )
        attack_cats[labels == 0] = "Normal"

        # Drop non-feature columns
        drop_cols = [c for c in UNSW_DROP_COLS if c in df.columns]
        df = df.drop(columns=drop_cols)

        # Label-encode categorical columns
        for cat in UNSW_CATEGORICAL:
            if cat in df.columns:
                le = LabelEncoder()
                df[cat] = le.fit_transform(df[cat].astype(str))
                self.label_encoders[cat] = le

        # Convert to float, fill NaN with column median (median imputation)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.fillna(df.median())
        df = df.fillna(0.0)  # fallback for all-NaN columns

        # Log1p on numerical columns (clip negative values to 0)
        num_cols = [c for c in df.columns if c not in UNSW_CATEGORICAL]
        df[num_cols] = np.log1p(df[num_cols].clip(lower=0))

        # Correlation filter
        df = self._correlation_filter(df)

        # Min-Max normalisation fitted on full dataset
        features = self.scaler.fit_transform(df.values.astype(np.float32))
        self.feature_names = df.columns.tolist()
        self.input_dim = len(self.feature_names)

        print(f"Features after preprocessing: {self.input_dim}  (dropped {len(self.dropped_features)} correlated)")
        return features, labels, attack_cats

    def _correlation_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]
        self.dropped_features = to_drop
        if to_drop:
            preview = to_drop[:5]
            more = f" … (+{len(to_drop) - 5} more)" if len(to_drop) > 5 else ""
            print(f"Correlation filter: dropping {len(to_drop)} features: {preview}{more}")
        return df.drop(columns=to_drop)


# ---------------------------------------------------------------------------
# CICIDS-2017 (secondary dataset)
# ---------------------------------------------------------------------------

class CICIDSDataLoader:
    """Loads and preprocesses a single CICIDS-2017 CSV file."""

    def __init__(self, data_path: str, batch_size: int = 256, random_state: int = 42):
        self.data_path = data_path
        self.batch_size = batch_size
        self.random_state = random_state
        self.scaler = MinMaxScaler()
        self.feature_names: list = []
        self.input_dim: int = 0

    def load(self, filename: str = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"):
        filepath = os.path.join(self.data_path, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"CICIDS2017 file not found: {filepath}\n"
                "Download from: https://www.unb.ca/cic/datasets/ids-2017.html\n"
                f"and place '{filename}' inside '{self.data_path}'"
            )

        print(f"Loading CICIDS2017 from {filepath} …")
        df = pd.read_csv(filepath, low_memory=False)
        df.columns = df.columns.str.strip()

        if CICIDS_LABEL_COL not in df.columns:
            raise ValueError(
                f"Label column '{CICIDS_LABEL_COL}' not found. "
                f"Available: {df.columns.tolist()}"
            )

        labels = (df[CICIDS_LABEL_COL] != "BENIGN").astype(int).values
        df = df.drop(columns=[CICIDS_LABEL_COL])

        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.fillna(0).replace([np.inf, -np.inf], 0)
        df = df.clip(lower=0)
        df = np.log1p(df)

        features = self.scaler.fit_transform(df.values.astype(np.float32))
        self.feature_names = df.columns.tolist()
        self.input_dim = len(self.feature_names)
        print(f"CICIDS2017 loaded: {len(features):,} samples, {self.input_dim} features")

        idx = np.arange(len(features))
        idx_tr, idx_temp, y_tr, y_temp = train_test_split(
            idx, labels, test_size=0.30, random_state=self.random_state, stratify=labels
        )
        idx_val, idx_test, y_val, y_test = train_test_split(
            idx_temp, y_temp, test_size=0.50, random_state=self.random_state, stratify=y_temp
        )

        X_normal = features[idx_tr][y_tr == 0]
        train_loader = TorchDataLoader(
            NetworkTrafficDataset(X_normal), batch_size=self.batch_size, shuffle=True
        )
        val_loader = TorchDataLoader(
            NetworkTrafficDataset(features[idx_val], y_val),
            batch_size=self.batch_size, shuffle=False,
        )
        test_loader = TorchDataLoader(
            NetworkTrafficDataset(features[idx_test], y_test),
            batch_size=self.batch_size, shuffle=False,
        )

        data_info = {
            "train_normal": X_normal,
            "X_test": features[idx_test],
            "y_test": y_test,
            "feature_names": self.feature_names,
            "input_dim": self.input_dim,
        }
        return train_loader, val_loader, test_loader, data_info

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(data)
