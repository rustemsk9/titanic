"""Titanic preprocessing, feature engineering, and pipeline utilities."""

import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRFClassifier

from config import TRAIN_CSV, RANDOM_STATE

RARE_TITLES = {
    "Lady",
    "Countess",
    "Capt",
    "Col",
    "Don",
    "Dr",
    "Major",
    "Rev",
    "Sir",
    "Jonkheer",
    "Dona",
    "Master",
}

AGE_LIFE_STAGE_BINS = [0, 5, 12, 18, 35, 60, 100]

FREQUENCY_SPECS = {
    "PeopleInTicket": ["Ticket"],
    "ProfileCount": ["Sex", "AgeLifeStage"],
    "TitlePclassCount": ["Title", "Pclass"],
}


def extract_title(name):
    if pd.isna(name):
        return "Unknown"
    match = re.search(r",\s*([^.]*)\.", str(name))
    title = match.group(1).strip() if match else "Unknown"
    if title in {"Mlle", "Ms"}:
        return "Miss"
    if title == "Mme":
        return "Mrs"
    if title in RARE_TITLES:
        return "Rare"
    return title


def ticket_prefix(ticket):
    if pd.isna(ticket):
        return "NONE"
    cleaned = re.sub(r"[./]", " ", str(ticket))
    parts = cleaned.split()
    if len(parts) == 1 and parts[0].isdigit():
        return "NONE"
    return parts[0].upper()


def cabin_deck(cabin):
    if pd.isna(cabin) or not str(cabin).strip():
        return "Unknown"
    deck = str(cabin).strip()[0].upper()
    if deck in ["F", "G", "T"]:
        return "Low-Deck"
    if deck in ["A", "B", "C"]:
        return "High-Deck"
    return deck


def get_feature_columns(feature_set="legacy-core"):
    if feature_set == "legacy-core":
        cat_cols = ["Title", "TicketPrefix", "Embarked"]
        num_cols = [
            "Sex",
            "Age",
            "Fare",
            "AgeLifeStage",
            "FareQuartile",
            "ProfileCount",
            "TitlePclassCount",
            "FarePerPerson",
            "FamilyCount",
            "IsAlone",
        ]
    elif feature_set == "deck-ticket":
        cat_cols = ["Deck", "TicketPrefix", "Embarked"]
        num_cols = [
            "Pclass",
            "Sex",
            "Age",
            "Fare",
            "AgeLifeStage",
            "FareQuartile",
            "ProfileCount",
            "TitlePclassCount",
            "PeopleInTicket",
            "FarePerPerson",
            "FamilyCount",
            "GroupSize",
            "IsAlone",
        ]
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")
    return cat_cols, num_cols


def build_features(df, ticket_counts):
    df = df.copy()
    df["Title"] = df["Name"].apply(extract_title)
    df["Age"] = df["Age"].fillna(df["Age"].mean())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    fare_q = pd.qcut(df["Fare"], q=4, labels=False, duplicates="drop").astype(float)
    fare_q_default = float(fare_q.dropna().median()) if fare_q.notna().any() else 1.0
    df["FareQuartile"] = fare_q.fillna(fare_q_default).astype(int)

    age_stage = pd.cut(
        df["Age"].clip(lower=0, upper=100),
        bins=AGE_LIFE_STAGE_BINS,
        labels=False,
        include_lowest=True,
    ).astype(float)
    age_stage_default = (
        float(age_stage.dropna().median()) if age_stage.notna().any() else 3.0
    )
    df["AgeLifeStage"] = age_stage.fillna(age_stage_default).astype(int)

    df["TicketPrefix"] = df["Ticket"].apply(ticket_prefix)
    df["Deck"] = df["Cabin"].apply(cabin_deck)
    df["PeopleInTicket"] = df["Ticket"].map(ticket_counts).fillna(1)
    df["FamilyCount"] = df["Parch"] + df["SibSp"] + 1
    df["FarePerPerson"] = df["Fare"] / df["FamilyCount"].replace(0, 1)
    df["GroupSize"] = df[["FamilyCount", "PeopleInTicket"]].max(axis=1)
    df["Embarked"] = df["Embarked"].fillna(
        df["Embarked"].mode().iloc[0] if df["Embarked"].notna().any() else "S"
    )
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
    df["IsAlone"] = (df["FamilyCount"] == 1).astype(int)
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1}).fillna(0)

    # Check missing values in engineered features
    engineered_cols = [
        "Title",
        "Age",
        "Fare",
        "FareQuartile",
        "AgeLifeStage",
        "ProfileCount",
        "TitlePclassCount",
        "TicketPrefix",
        "Deck",
        "PeopleInTicket",
        "FamilyCount",
        "FarePerPerson",
        "GroupSize",
        "Embarked",
        "IsAlone",
        "Sex",
    ]
    # missing_counts = df[engineered_cols].isnull().sum()
    # if missing_counts.sum() > 0:
    #     print("Missing values in engineered features:")
    #     print(missing_counts[missing_counts > 0])
    # else:
    #     print("No missing values in engineered features")

    return df


def fit_category_maps(train_df, cat_cols):
    cat_maps = {}
    cat_dims = []
    for col in cat_cols:
        uniques = sorted(train_df[col].astype(str).unique().tolist())
        cat_maps[col] = {"Unknown": 0}
        cat_maps[col].update(
            {value: idx + 1 for idx, value in enumerate(uniques) if value != "Unknown"}
        )
        cat_dims.append(len(cat_maps[col]))
    return cat_maps, cat_dims


def apply_category_maps(df, cat_cols, cat_maps):
    encoded = df.copy()
    for col in cat_cols:
        encoded[col] = encoded[col].astype(str).map(cat_maps[col]).fillna(0).astype(int)
    return encoded


def count_unknown_categories(df, cat_cols, cat_maps):
    counts = {}
    for col in cat_cols:
        known = set(cat_maps[col].keys())
        counts[col] = int((~df[col].astype(str).isin(known)).sum())
    return counts


def fit_frequency_maps(df, frequency_specs):
    frequency_maps = {}
    for feature_name, cols in frequency_specs.items():
        key_series = df[cols].astype(str).agg("||".join, axis=1)
        frequency_maps[feature_name] = key_series.value_counts().to_dict()
    return frequency_maps


def apply_frequency_maps(df, frequency_specs, frequency_maps):
    enriched = df.copy()
    for feature_name, cols in frequency_specs.items():
        if feature_name not in frequency_maps:
            enriched[feature_name] = 1
            continue
        key_series = enriched[cols].astype(str).agg("||".join, axis=1)
        enriched[feature_name] = (
            key_series.map(frequency_maps[feature_name]).fillna(1).astype(int)
        )
    return enriched


def prepare_titanic_split(X_train_raw, X_test_raw, feature_set="legacy-core"):
    ticket_counts = X_train_raw["Ticket"].value_counts()
    X_train_feat = build_features(X_train_raw, ticket_counts)
    X_test_feat = build_features(X_test_raw, ticket_counts)

    frequency_maps = fit_frequency_maps(X_train_feat, FREQUENCY_SPECS)
    X_train_feat = apply_frequency_maps(X_train_feat, FREQUENCY_SPECS, frequency_maps)
    X_test_feat = apply_frequency_maps(X_test_feat, FREQUENCY_SPECS, frequency_maps)

    cat_cols, num_cols = get_feature_columns(feature_set)
    X_train_sel = X_train_feat[cat_cols + num_cols].copy()
    X_test_sel = X_test_feat[cat_cols + num_cols].copy()

    cat_maps, cat_dims = fit_category_maps(X_train_sel, cat_cols)
    X_train_enc = apply_category_maps(X_train_sel, cat_cols, cat_maps)
    X_test_enc = apply_category_maps(X_test_sel, cat_cols, cat_maps)

    return (
        X_train_enc,
        X_test_enc,
        {
            "feature_set": feature_set,
            "ticket_counts": ticket_counts,
            "frequency_maps": frequency_maps,
            "cat_cols": cat_cols,
            "num_cols": num_cols,
            "cat_maps": cat_maps,
            "cat_dims": cat_dims,
        },
    )


def transform_external_titanic(df, preprocess_state):
    engineered = build_features(df, preprocess_state["ticket_counts"])
    engineered = apply_frequency_maps(
        engineered,
        FREQUENCY_SPECS,
        preprocess_state.get("frequency_maps", {}),
    )
    selected = engineered[
        preprocess_state["cat_cols"] + preprocess_state["num_cols"]
    ].copy()
    return apply_category_maps(
        selected, preprocess_state["cat_cols"], preprocess_state["cat_maps"]
    )


def resolve_runtime_devices():
    """Resolve runtime devices for torch and xgboost.

    Policy:
    - CUDA available: torch=cuda, xgboost=cuda
    - Else MPS available: torch=mps, xgboost=cpu (xgboost has no MPS backend)
    - Else: torch=cpu, xgboost=cpu
    """
    has_cuda = torch.cuda.is_available()
    has_mps = bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and torch.backends.mps.is_built()
    )

    if has_cuda:
        return {
            "torch_device": "cuda",
            "xgb_device": "cuda",
            "profile": "cuda",
        }
    if has_mps:
        return {
            "torch_device": "mps",
            "xgb_device": "cpu",
            "profile": "mps",
        }
    return {
        "torch_device": "cpu",
        "xgb_device": "cpu",
        "profile": "cpu",
    }


class MultiCatNeuralVec(nn.Module):
    def __init__(self, cat_dims, embedding_dims):
        super().__init__()
        if isinstance(embedding_dims, int):
            embedding_dims = [embedding_dims] * len(cat_dims)
        if len(embedding_dims) != len(cat_dims):
            raise ValueError("embedding_dims must match cat_dims length")

        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(cat_dim, emb_dim)
                for cat_dim, emb_dim in zip(cat_dims, embedding_dims)
            ]
        )
        self.fc1 = nn.Linear(sum(embedding_dims), 16)
        self.fc2 = nn.Linear(16, 1)

    def embedding_features(self, x):
        embedded = [emb(x[:, idx]) for idx, emb in enumerate(self.embeddings)]
        return torch.cat(embedded, dim=1)

    def forward(self, x):
        features = self.embedding_features(x)
        x = torch.relu(self.fc1(features))
        return self.fc2(x)


class NeuralVecTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        cat_dims,
        embedding_dims=3,
        epochs=100,
        lr=0.005,
        batch_size=128,
        seed=42,
        class_weight=None,
        device="auto",
    ):
        self.cat_dims = cat_dims
        self.embedding_dims = embedding_dims
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.class_weight = class_weight
        # Keep constructor params immutable for sklearn.clone compatibility.
        self.device = device
        self.model_ = None

    def _resolve_torch_device(self):
        if isinstance(self.device, torch.device):
            return self.device
        if self.device in (None, "auto"):
            return torch.device(resolve_runtime_devices()["torch_device"])
        return torch.device(str(self.device))

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.torch_device_ = self._resolve_torch_device()
        self.model_ = MultiCatNeuralVec(self.cat_dims, self.embedding_dims).to(
            self.torch_device_
        )
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)

        y = np.asarray(y).astype(int)
        pos_weight_value = 1.0
        if self.class_weight == "balanced":
            class_counts = np.bincount(y)
            if len(class_counts) >= 2 and class_counts[1] > 0:
                pos_weight_value = class_counts[0] / class_counts[1]

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32).to(
                self.torch_device_
            )
        )

        X_array = np.array(X, dtype=np.int64)
        X_tensor = torch.tensor(X_array, dtype=torch.long).to(self.torch_device_)
        y_tensor = (
            torch.tensor(y, dtype=torch.float32).view(-1, 1).to(self.torch_device_)
        )
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        self.model_.train()
        for _ in range(self.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model_(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        return self

    def transform(self, X):
        check_is_fitted(self, "model_")
        if not hasattr(self, "torch_device_"):
            self.torch_device_ = self._resolve_torch_device()
        self.model_.eval()
        with torch.no_grad():
            X_array = np.array(X, dtype=np.int64)
            X_tensor = torch.tensor(X_array, dtype=torch.long).to(self.torch_device_)
            embedded = self.model_.embedding_features(X_tensor).cpu().numpy()
        return embedded


def build_pipeline(
    cat_cols,
    cat_dims,
    num_cols,
    scale_pos_weight=1.0,
    classifier=None,
):
    runtime_devices = resolve_runtime_devices()

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", KNNImputer(n_neighbors=5)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        (
                            "neural_vec",
                            NeuralVecTransformer(
                                cat_dims=cat_dims,
                                class_weight="balanced",
                                device=runtime_devices["torch_device"],
                            ),
                        )
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    if classifier is None:
        classifier = XGBRFClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            device=runtime_devices["xgb_device"],
        )
    else:
        classifier = clone(classifier)
        params = classifier.get_params()
        if "scale_pos_weight" in params:
            classifier.set_params(scale_pos_weight=scale_pos_weight)
        if "eval_metric" in params and params.get("eval_metric") is None:
            classifier.set_params(eval_metric="logloss")
        if "device" in params:
            classifier.set_params(device=runtime_devices["xgb_device"])

    return Pipeline(
        [
            ("features", preprocess),
            ("clf", classifier),
        ]
    )


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Compatibility wrapper kept for older scripts and notebooks."""

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self.ticket_counts_ = X_df["Ticket"].value_counts()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        return build_features(X_df, self.ticket_counts_)


class FeatureSelectionTransformer(BaseEstimator, TransformerMixin):
    """No-op selector kept to preserve older interfaces."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self.cols_to_drop_ = []
        self.cols_to_keep_ = list(X_df.columns)
        self.mi_ranking_ = pd.Series(dtype=float)
        self.chi2_ranking_ = pd.Series(dtype=float)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        return X_df.copy()

    def get_feature_selection_results(self):
        return {
            "variance_threshold": {
                "threshold": None,
                "dropped_cols": [],
            },
            "mutual_information": {},
            "chi2_scores": {},
        }


class AdaptiveScaler(BaseEstimator, TransformerMixin):
    """Compatibility scaler with corrected Titanic continuous columns."""

    _CONTINUOUS_COLS = [
        "Age",
        "Fare",
        "FarePerPerson",
        "FamilyCount",
        "PeopleInTicket",
        "GroupSize",
    ]

    def __init__(self, scale=True):
        self.scale = scale

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self.cont_cols_ = [c for c in self._CONTINUOUS_COLS if c in X_df.columns]
        self.bin_cols_ = [c for c in X_df.columns if c not in self.cont_cols_]
        if self.scale and self.cont_cols_:
            self.scaler_ = StandardScaler().fit(X_df[self.cont_cols_])
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        if self.scale and self.cont_cols_:
            X_df[self.cont_cols_] = self.scaler_.transform(X_df[self.cont_cols_])
        return X_df


def load_train_data():
    """Load Titanic train.csv and return raw X and binary y."""
    df = pd.read_csv(TRAIN_CSV, na_values=["?", ""])
    if "Survived" not in df.columns:
        raise ValueError("Expected Titanic target column 'Survived' in train.csv")
    print(f"Loaded Missing values: {df.isna().any().any()}")
    print(f"Shape: {df.shape}")
    X = df.drop(columns=["Survived"])
    y = df["Survived"].astype(int)
    return X, y


def select_features(X, y):
    """Legacy helper retained for compatibility."""
    sel = FeatureSelectionTransformer()
    sel.fit(X, y)
    return sel.transform(X), sel.get_feature_selection_results()


def build_preprocessors(X=None):
    """Legacy helper retained for compatibility."""
    return AdaptiveScaler(scale=False), AdaptiveScaler(scale=True)
