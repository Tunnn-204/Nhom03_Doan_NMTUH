import time
import numpy as np
import xgboost as xgb
from config import (
    CV_FOLDS, DATA_SPLIT_SEED, MAX_CV_RUNTIME_SEC,
    MAX_OVERFIT_GAP, MAX_MODEL_SIZE_MB, PENALTY_WEIGHT,
    RECALL_AT_K_RATIO, AVG_DEFAULT_LOSS_VND, REVIEW_COST_VND, PREVENTION_RATE
)


def average_precision_np(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Tính PR-AUC (Average Precision) chuẩn bằng thuần NumPy."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_scores = np.asarray(y_scores, dtype=np.float64)
    total_pos = np.sum(y_true == 1)
    if total_pos == 0:
        return 0.0

    order = np.argsort(-y_scores, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = y_scores[order]

    distinct_idx = np.where(np.diff(scores_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    precisions = tps / (tps + fps)
    recalls = tps / total_pos
    recalls_prev = np.r_[0.0, recalls[:-1]]

    return float(np.sum((recalls - recalls_prev) * precisions))


def brier_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tính Brier Score bằng thuần NumPy."""
    return float(np.mean((np.asarray(y_prob, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)) ** 2))


def stratified_kfold_splits(y: np.ndarray, n_splits: int = 5, random_state: int = 42):
    """Tạo Stratified K-Fold bằng thuần NumPy."""
    rng = np.random.default_rng(random_state)
    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0].copy()
        rng.shuffle(cls_idx)
        for i, idx in enumerate(cls_idx):
            folds[i % n_splits].append(idx)

    all_idx = np.arange(len(y))
    splits = []
    for k in range(n_splits):
        val_idx = np.array(folds[k], dtype=int)
        mask = np.ones(len(y), dtype=bool)
        mask[val_idx] = False
        splits.append((all_idx[mask], val_idx))
    return splits


def compute_recall_at_k(y_true: np.ndarray, y_probs: np.ndarray, k_ratio: float = RECALL_AT_K_RATIO) -> float:
    k_count = max(1, int(len(y_true) * k_ratio))
    top_k_indices = np.argsort(y_probs)[::-1][:k_count]
    total_positives = max(1, int(np.sum(y_true)))
    return float(np.sum(y_true[top_k_indices]) / total_positives)


class NativeXGBWrapper:
    """Dùng trực tiếp lõi xgb.train của XGBoost, không cần scikit-learn."""
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.3,
                 subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0,
                 scale_pos_weight=1.0, random_state=42, n_jobs=4):
        self.num_boost_round = int(round(n_estimators))
        self.xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_depth": int(round(max_depth)),
            "eta": float(learning_rate),
            "subsample": float(subsample),
            "colsample_bytree": float(colsample_bytree),
            "lambda": float(reg_lambda),
            "scale_pos_weight": float(scale_pos_weight),
            "seed": int(random_state),
            "nthread": int(n_jobs),
            "verbosity": 0,
        }
        self.booster = None

    def fit(self, X, y):
        dtrain = xgb.DMatrix(np.asarray(X, dtype=np.float32), label=np.asarray(y, dtype=np.float32))
        self.booster = xgb.train(self.xgb_params, dtrain, num_boost_round=self.num_boost_round)
        return self

    def predict_proba(self, X):
        dmat = xgb.DMatrix(np.asarray(X, dtype=np.float32))
        p1 = self.booster.predict(dmat)
        return np.column_stack([1.0 - p1, p1])

    def get_booster(self):
        return self.booster


class CreditHPOObjective:
    def __init__(self, X_dev, y_dev, algorithm_name="Unknown", seed=42):
        self.X_dev = X_dev.values if hasattr(X_dev, "values") else np.asarray(X_dev)
        self.y_dev = np.asarray(y_dev)
        self.algorithm_name = algorithm_name
        self.seed = seed
        self.splits = stratified_kfold_splits(self.y_dev, n_splits=CV_FOLDS, random_state=DATA_SPLIT_SEED)
        self.trials_log = []
        self.best_feasible_score = -np.inf
        self.best_params = None
        self.total_model_fits = 0

    def evaluate(self, params: dict) -> float:
        trial_id = len(self.trials_log) + 1
        clean_params = {
            "n_estimators": int(round(params["n_estimators"])),
            "max_depth": int(round(params["max_depth"])),
            "learning_rate": float(params["learning_rate"]),
            "subsample": float(params["subsample"]),
            "colsample_bytree": float(params["colsample_bytree"]),
            "reg_lambda": float(params["reg_lambda"]),
            "scale_pos_weight": float(params["scale_pos_weight"]),
        }

        start_time = time.perf_counter()
        train_praucs, val_praucs, val_briers, val_recalls = [], [], [], []
        last_model = None

        for train_idx, val_idx in self.splits:
            X_tr, y_tr = self.X_dev[train_idx], self.y_dev[train_idx]
            X_va, y_va = self.X_dev[val_idx], self.y_dev[val_idx]

            model = NativeXGBWrapper(**clean_params, random_state=DATA_SPLIT_SEED, n_jobs=4)
            model.fit(X_tr, y_tr)
            self.total_model_fits += 1
            last_model = model

            prob_tr = model.predict_proba(X_tr)[:, 1]
            prob_va = model.predict_proba(X_va)[:, 1]

            train_praucs.append(average_precision_np(y_tr, prob_tr))
            val_praucs.append(average_precision_np(y_va, prob_va))
            val_briers.append(brier_score_np(y_va, prob_va))
            val_recalls.append(compute_recall_at_k(y_va, prob_va, RECALL_AT_K_RATIO))

        runtime_sec = time.perf_counter() - start_time
        mean_train_prauc = float(np.mean(train_praucs))
        mean_val_prauc = float(np.mean(val_praucs))
        mean_val_brier = float(np.mean(val_briers))
        mean_val_recall = float(np.mean(val_recalls))
        overfit_gap = mean_train_prauc - mean_val_prauc
        mean_size_mb = len(last_model.get_booster().save_raw()) / (1024 * 1024)

        g1_runtime = runtime_sec - MAX_CV_RUNTIME_SEC
        g2_overfit = overfit_gap - MAX_OVERFIT_GAP
        g3_size = mean_size_mb - MAX_MODEL_SIZE_MB

        total_violation = (
            max(0.0, g1_runtime / MAX_CV_RUNTIME_SEC)
            + max(0.0, g2_overfit / MAX_OVERFIT_GAP)
            + max(0.0, g3_size / MAX_MODEL_SIZE_MB)
        )
        is_feasible = (g1_runtime <= 0.0) and (g2_overfit <= 0.0) and (g3_size <= 0.0)
        penalized_obj = mean_val_prauc - PENALTY_WEIGHT * total_violation

        if is_feasible and mean_val_prauc > self.best_feasible_score:
            self.best_feasible_score = mean_val_prauc
            self.best_params = clean_params.copy()
        elif self.best_params is None:
            self.best_params = clean_params.copy()

        current_best = (
            self.best_feasible_score
            if self.best_feasible_score > -np.inf
            else mean_val_prauc
        )

        self.trials_log.append({
            "algorithm": self.algorithm_name,
            "seed": self.seed,
            "trial_id": trial_id,
            **clean_params,
            "val_pr_auc": mean_val_prauc,
            "val_brier": mean_val_brier,
            "val_recall_at_k": mean_val_recall,
            "train_pr_auc": mean_train_prauc,
            "overfit_gap": overfit_gap,
            "runtime_sec": runtime_sec,
            "model_size_mb": mean_size_mb,
            "g1_runtime_viol": max(0.0, g1_runtime),
            "g2_overfit_viol": max(0.0, g2_overfit),
            "g3_size_viol": max(0.0, g3_size),
            "total_violation": total_violation,
            "is_feasible": int(is_feasible),
            "penalized_objective": penalized_obj,
            "best_so_far": current_best,
        })

        return penalized_obj


def evaluate_on_holdout_test(best_params: dict, X_dev, y_dev, X_test, y_test) -> dict:
    X_dev_arr = X_dev.values if hasattr(X_dev, "values") else np.asarray(X_dev)
    X_test_arr = X_test.values if hasattr(X_test, "values") else np.asarray(X_test)

    model = NativeXGBWrapper(**best_params, random_state=DATA_SPLIT_SEED, n_jobs=4)
    t0 = time.perf_counter()
    model.fit(X_dev_arr, y_dev)
    fit_time = time.perf_counter() - t0

    t_inf = time.perf_counter()
    probs = model.predict_proba(X_test_arr)[:, 1]
    latency_ms_per_1k = ((time.perf_counter() - t_inf) / len(X_test_arr)) * 1000.0 * 1000.0

    model_size_mb = len(model.get_booster().save_raw()) / (1024 * 1024)

    test_pr_auc = average_precision_np(y_test, probs)
    test_brier = brier_score_np(y_test, probs)
    test_recall_k = compute_recall_at_k(y_test, probs, RECALL_AT_K_RATIO)

    k_count = max(1, int(len(y_test) * RECALL_AT_K_RATIO))
    top_k_indices = np.argsort(probs)[::-1][:k_count]
    preds_top_k = np.zeros_like(y_test)
    preds_top_k[top_k_indices] = 1

    tp = int(np.sum((preds_top_k == 1) & (y_test == 1)))
    fp = int(np.sum((preds_top_k == 1) & (y_test == 0)))

    prevented_loss_vnd = tp * PREVENTION_RATE * AVG_DEFAULT_LOSS_VND
    processing_cost_vnd = (tp + fp) * REVIEW_COST_VND
    net_benefit_vnd = prevented_loss_vnd - processing_cost_vnd

    return {
        "test_pr_auc": test_pr_auc,
        "test_brier": test_brier,
        "test_recall_at_20pct": test_recall_k,
        "fit_time_sec": fit_time,
        "latency_ms_per_1k": latency_ms_per_1k,
        "model_size_mb": model_size_mb,
        "tp_caught": tp,
        "fp_false_alarm": fp,
        "prevented_loss_m_vnd": prevented_loss_vnd / 1e6,
        "processing_cost_m_vnd": processing_cost_vnd / 1e6,
        "net_benefit_m_vnd": net_benefit_vnd / 1e6,
        "model": model,
        "test_probs": probs,
    }