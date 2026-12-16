import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _parse_metric(val):
    """Парсит '0.04089 ± 0.00012' -> 0.04089; числовое значение возвращает как есть."""
    if isinstance(val, str):
        return float(val.split("±")[0].strip())
    return float(val)


class Evaluator:
    def __init__(self, results_dir="results", graphics_dir="graphics"):
        self.results_dir = results_dir
        self.graphics_dir = graphics_dir
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.graphics_dir, exist_ok=True)
        self.results = []

    def evaluate(self, model_name, y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        self.results.append({"Model": model_name, "MAE": mae, "RMSE": rmse})
        print(f"{model_name:<20} -> MAE: {mae:.5f}, RMSE: {rmse:.5f}")

    def save_results(self, filename="experiment_results.xlsx"):
        df = pd.DataFrame(self.results)
        path = os.path.join(self.results_dir, filename)
        df.to_excel(path, index=False)
        print(f"Результаты сохранены в {path}")

    def plot_trajectory(self, y_true, y_pred, user_idx=0, model_tag=None):
        plt.figure(figsize=(10, 5))
        true_vals = y_true[user_idx, :]
        pred_vals = y_pred[user_idx, :]

        title_suffix = f" [{model_tag}]" if model_tag else ""
        plt.plot(true_vals, marker="o", label="Реальные", color="blue")
        plt.plot(pred_vals, marker="s", label="Прогноз", color="red", linestyle="--")
        plt.title(f"Сравнение прогноза и реальности (Пользователь {user_idx}){title_suffix}")
        plt.xlabel("Жанр (псевдокласс)")
        plt.ylabel("Доля прослушиваний")
        plt.legend()
        plt.grid(True, alpha=0.3)

        safe_tag = (
            "_" + model_tag.lower().replace(" ", "_").replace("(", "")
            .replace(")", "").replace("=", "")
            if model_tag else ""
        )
        filename = f"trajectory_comparison{safe_tag}_u{user_idx}.png"
        path = os.path.join(self.graphics_dir, filename)
        plt.savefig(path)
        plt.close()
        print(f"График траектории сохранен в {path}")

    def plot_model_comparison(self):
        df = pd.DataFrame(self.results)
        maes = [_parse_metric(v) for v in df["MAE"]]
        plt.figure(figsize=(10, 6))
        plt.bar(df["Model"], maes, color="skyblue")
        plt.title("Сравнение моделей по метрике MAE (ниже - лучше)")
        plt.ylabel("MAE")
        plt.xticks(rotation=45)
        plt.tight_layout()
        path = os.path.join(self.graphics_dir, "model_comparison.png")
        plt.savefig(path)
        plt.close()
        print(f"График сравнения сохранен в {path}")


def bootstrap_user_ci(y_true, y_pred, user_ids, n_boot=1000, alpha=0.05, seed=42):
    """
    Bootstrap 95% CI для MAE и RMSE на уровне пользователей.
    user_ids — массив любой длины с метками пользователей (будут преобразованы
    в компактный индекс 0..U-1). Примеры: (N, K), user_ids: (N,).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    user_ids = np.asarray(user_ids)
    if len(y_true) == 0 or len(user_ids) == 0:
        return None

    rng = np.random.default_rng(seed)
    _, u_idx = np.unique(user_ids, return_inverse=True)
    n_users = int(u_idx.max()) + 1
    K = y_true.shape[1]

    err = y_pred - y_true
    abs_err = np.abs(err).sum(axis=1)      # (N,) сумма по жанрам
    sq_err = (err ** 2).sum(axis=1)        # (N,)

    # Per-user суммы (быстро, через bincount)
    user_abs = np.bincount(u_idx, weights=abs_err, minlength=n_users)
    user_sq = np.bincount(u_idx, weights=sq_err, minlength=n_users)
    user_cnt = np.bincount(u_idx, minlength=n_users).astype(np.float64)
    user_elem = user_cnt * K               # элементов на пользователя

    point_mae = float(user_abs.sum() / user_elem.sum())
    point_rmse = float(np.sqrt(user_sq.sum() / user_elem.sum()))

    maes = np.empty(n_boot)
    rmses = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_users, size=n_users)
        maes[b] = user_abs[idx].sum() / user_elem[idx].sum()
        rmses[b] = np.sqrt(user_sq[idx].sum() / user_elem[idx].sum())

    def _stats(arr, point):
        return {
            "point": point,
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
            "ci_low": float(np.percentile(arr, 100 * alpha / 2)),
            "ci_high": float(np.percentile(arr, 100 * (1 - alpha / 2))),
        }

    return {"MAE": _stats(maes, point_mae), "RMSE": _stats(rmses, point_rmse)}


def paired_bootstrap_diff(y_true, y_pred_a, y_pred_b, user_ids, n_boot=1000, seed=42):
    """
    Paired bootstrap для разницы MAE_a − MAE_b на уровне пользователей.
    Возвращает dict с point_diff, ci_low, ci_high, p_value (двусторонний).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred_a = np.asarray(y_pred_a, dtype=np.float64)
    y_pred_b = np.asarray(y_pred_b, dtype=np.float64)
    user_ids = np.asarray(user_ids)
    if len(y_true) == 0 or len(user_ids) == 0:
        return None

    rng = np.random.default_rng(seed)
    _, u_idx = np.unique(user_ids, return_inverse=True)
    n_users = int(u_idx.max()) + 1
    K = y_true.shape[1]

    err_a = np.abs(y_pred_a - y_true).sum(axis=1)
    err_b = np.abs(y_pred_b - y_true).sum(axis=1)
    diff_err = err_a - err_b              # (N,)

    user_diff = np.bincount(u_idx, weights=diff_err, minlength=n_users)
    user_cnt = np.bincount(u_idx, minlength=n_users).astype(np.float64)
    user_elem = user_cnt * K

    point_diff = float(user_diff.sum() / user_elem.sum())

    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_users, size=n_users)
        diffs[b] = user_diff[idx].sum() / user_elem[idx].sum()

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    # Двусторонний bootstrap p-value: 2 * min(P(diff<=0), P(diff>=0))
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"point_diff": point_diff, "ci_low": ci_low, "ci_high": ci_high,
            "p_value": float(p)}