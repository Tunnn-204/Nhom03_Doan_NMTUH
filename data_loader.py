import os
import numpy as np
import pandas as pd
from config import CSV_FILE_PATH, OUTPUT_DIR, DATA_SPLIT_SEED, TEST_SIZE

FEATURE_NAMES = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

TARGET_NAME = "default.payment.next.month"


class NumpyStandardScaler:
    """Chuẩn hóa Z-score bằng thuần NumPy (thay thế sklearn.preprocessing.StandardScaler)."""
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(arr, axis=0)
        self.scale_ = np.std(arr, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64)
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def stratified_split(X: pd.DataFrame, y: np.ndarray, test_size=0.2, train_size=None, random_state=42):
    """Chia tập dữ liệu phân tầng bằng thuần NumPy (thay thế sklearn train_test_split)."""
    rng = np.random.default_rng(random_state)
    train_idx, test_idx = [], []

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0].copy()
        rng.shuffle(cls_idx)
        if train_size is not None:
            ratio = train_size if isinstance(train_size, float) else (train_size / len(y))
            n_train = max(1, min(len(cls_idx) - 1, int(round(len(cls_idx) * ratio))))
            n_test = len(cls_idx) - n_train
        else:
            n_test = max(1, min(len(cls_idx) - 1, int(round(len(cls_idx) * test_size))))
            n_train = len(cls_idx) - n_test

        test_idx.extend(cls_idx[:n_test])
        train_idx.extend(cls_idx[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return (
        X.iloc[train_idx].reset_index(drop=True),
        X.iloc[test_idx].reset_index(drop=True),
        y[train_idx],
        y[test_idx],
    )


def load_credit_data(csv_path: str = CSV_FILE_PATH, sample_size: int = None, export_eda: bool = True):
    """Đọc trực tiếp UCI_Credit_Card.csv, không phụ thuộc scikit-learn."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Không tìm thấy file '{csv_path}'. Hãy đặt UCI_Credit_Card.csv cùng thư mục dự án."
        )

    df = pd.read_csv(csv_path)

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    target_col = TARGET_NAME if TARGET_NAME in df.columns else df.columns[-1]
    y = df[target_col].astype(int).values
    X = df.drop(columns=[target_col]).copy()

    if X.shape[1] == len(FEATURE_NAMES):
        X.columns = FEATURE_NAMES

    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    if "EDUCATION" in X.columns:
        X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    if "MARRIAGE" in X.columns:
        X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})

    if export_eda:
        eda_df = X.describe().T[["count", "mean", "std", "min", "50%", "max"]].copy()
        eda_df.index.name = "Feature"
        eda_df.to_csv(os.path.join(OUTPUT_DIR, "eda_summary.csv"))

    if sample_size is not None and sample_size < len(X):
        X, _, y, _ = stratified_split(X, y, train_size=sample_size, random_state=DATA_SPLIT_SEED)

    X_dev, X_test, y_dev, y_test = stratified_split(X, y, test_size=TEST_SIZE, random_state=DATA_SPLIT_SEED)

    scaler = NumpyStandardScaler()
    X_dev_scaled = pd.DataFrame(scaler.fit_transform(X_dev), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    return X_dev_scaled, X_test_scaled, y_dev, y_test, scaler, X_dev