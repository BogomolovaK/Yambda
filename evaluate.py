import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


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
    plt.title(
        f"Сравнение прогноза и реальности (Пользователь {user_idx}){title_suffix}"
    )
    plt.xlabel("Жанр (псевдокласс)")
    plt.ylabel("Доля прослушиваний")
    plt.legend()
    plt.grid(True, alpha=0.3)

    safe_tag = (
        "_"
        + model_tag.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("=", "")
        if model_tag
        else ""
    )
    filename = f"trajectory_comparison{safe_tag}_u{user_idx}.png"
    path = os.path.join(self.graphics_dir, filename)
    plt.savefig(path)
    plt.close()
    print(f"График траектории сохранен в {path}")

  def plot_model_comparison(self):
    df = pd.DataFrame(self.results)
    plt.figure(figsize=(10, 6))
    plt.bar(df["Model"], df["MAE"], color="skyblue")
    plt.title("Сравнение моделей по метрике MAE (ниже - лучше)")
    plt.ylabel("MAE")
    plt.xticks(rotation=45)
    plt.tight_layout()

    path = os.path.join(self.graphics_dir, "model_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"График сравнения сохранен в {path}")