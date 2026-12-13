# КРИТИЧНО: ограничиваем потоки ДО импорта numpy, polars, sklearn и torch!
import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["POLARS_MAX_THREADS"] = "2"

import argparse
import gc
import time
import torch

torch.set_num_threads(2)

from baseline_and_classic import NaiveForecaster, RegressionForecaster, SMAForecaster
from data_pipeline import DataPipeline
from evaluate import Evaluator
from neural_models import (
    GRUForecaster,
    LSTMForecaster,
    NBEATSForecaster,
    TransformerForecaster,
)

parser = argparse.ArgumentParser(
    description="Запуск экспериментов с моделями прогнозирования"
)
parser.add_argument(
    "--model",
    type=str,
    default="baseline",
    choices=["all", "baseline", "classic", "lstm", "gru", "transformer", "nbeats"],
    help="Какую модель тестировать",
)
parser.add_argument(
    "--max_users",
    type=int,
    default=500,
    help="Максимум пользователей (для <=3 ГБ RAM рекомендуется 200-400)",
)
parser.add_argument(
    "--epochs",
    type=int,
    default=25,
    help="Количество эпох обучения для нейросетей",
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=32,
    help="Размер батча для обучения нейросетей",
)
parser.add_argument(
    "--no_residual",
    action="store_true",
    help="Отключить предсказание поправки относительно SMA (прямой Softmax)",
)
parser.add_argument(
    "--rebuild_cache",
    action="store_true",
    help="Пересобрать processed_data.pt заново",
)
args = parser.parse_args()


def get_data(max_users=500, rebuild=False):
  """Загружает данные из кэша или запускает пайплайн с минимальным потреблением RAM."""
  cache_file = f"processed_data_u{max_users}.pt"

  if os.path.exists(cache_file) and not rebuild:
    print(f"Найден кэш данных ({cache_file}). Загрузка...")
    return torch.load(cache_file, map_location="cpu", weights_only=True)

  print("Кэш не найден. Запуск пайплайна обработки данных...")
  pipeline = DataPipeline(
      dataset_path="dataset",
      n_clusters=20,
      window_size=12,
      horizon=4,
      max_users=max_users,
  )
  data = pipeline.process()
  del pipeline
  gc.collect()

  print(f"Сохранение данных в кэш ({cache_file})...")
  torch.save(data, cache_file)
  return data


def main():
  print(
      f"=== ЗАПУСК ЭКСПЕРИМЕНТОВ (Режим: {args.model.upper()},"
      f" max_users={args.max_users}) ==="
  )

  train_X, train_y, test_X, test_y = get_data(
      max_users=args.max_users, rebuild=args.rebuild_cache
  )
  # Единая эталонная выборка для ВСЕХ моделей (исключает перекос при сравнении)
  test_y_np = test_y.numpy()
  evaluator = Evaluator()

  # --- БЛОК BASELINE ---
  if args.model in ["all", "baseline"]:
    print("\n--- ТЕСТИРОВАНИЕ BASELINE ---")
    evaluator.evaluate("Naive", test_y_np, NaiveForecaster().predict(test_X))
    sma_preds = SMAForecaster(window=8).predict(test_X)
    evaluator.evaluate("SMA (W=8)", test_y_np, sma_preds)
    evaluator.plot_trajectory(test_y_np, sma_preds, user_idx=0, model_tag="SMA_W8")
    del sma_preds
    gc.collect()

    if args.model != "all":
      evaluator.save_results(f"results_{args.model}.xlsx")
      return

  # --- БЛОК КЛАССИЧЕСКИХ МОДЕЛЕЙ ---
  if args.model in ["all", "classic"]:
    print("\n--- ТЕСТИРОВАНИЕ КЛАССИЧЕСКИХ МОДЕЛЕЙ ---")
    reg = RegressionForecaster()
    reg.fit(train_X, train_y)
    reg_preds = reg.predict(test_X)
    evaluator.evaluate("Linear Regression", test_y_np, reg_preds)
    evaluator.plot_trajectory(
        test_y_np, reg_preds, user_idx=0, model_tag="Linear_Regression"
    )
    del reg, reg_preds
    gc.collect()

    if args.model != "all":
      evaluator.save_results(f"results_{args.model}.xlsx")
      return

  # --- БЛОК НЕЙРОСЕТЕЙ (на полной выборке train_X и полном тесте test_X) ---
  input_dim = train_X.shape[2]
  seq_len = train_X.shape[1]
  output_dim = train_y.shape[1]
  use_residual = not args.no_residual

  all_models = {
      "lstm": (
          "LSTM",
          lambda: LSTMForecaster(
              input_dim,
              hidden_dim=48,
              num_layers=1,
              output_dim=output_dim,
              predict_residual=use_residual,
              sma_window=8,
          ),
      ),
      "gru": (
          "GRU",
          lambda: GRUForecaster(
              input_dim,
              hidden_dim=48,
              num_layers=1,
              output_dim=output_dim,
              predict_residual=use_residual,
              sma_window=8,
          ),
      ),
      "transformer": (
          "Transformer",
          lambda: TransformerForecaster(
              input_dim,
              d_model=32,
              nhead=2,
              num_layers=1,
              output_dim=output_dim,
              predict_residual=use_residual,
              sma_window=8,
          ),
      ),
      "nbeats": (
          "N-BEATS",
          lambda: NBEATSForecaster(
              input_dim,
              seq_len,
              hidden_dim=48,
              num_blocks=2,
              output_dim=output_dim,
              predict_residual=use_residual,
              sma_window=8,
          ),
      ),
  }

  if args.model == "all":
    models_to_run = list(all_models.values())
  elif args.model in all_models:
    models_to_run = [all_models[args.model]]
  else:
    models_to_run = []

  for name, model_fn in models_to_run:
    print(
        f"\n--- ОБУЧЕНИЕ НЕЙРОСЕТИ: {name} (epochs={args.epochs},"
        f" residual={use_residual}) ---"
    )
    start_time = time.time()
    model = model_fn()

    model.fit(
        train_X,
        train_y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=0.002,
    )
    preds = model.predict(test_X, batch_size=512)

    evaluator.evaluate(name, test_y_np, preds)
    evaluator.plot_trajectory(test_y_np, preds, user_idx=0, model_tag=name)
    print(f"Время обучения: {time.time() - start_time:.2f} сек")

    del model, preds
    gc.collect()

  print("\n=== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ===")
  if args.model == "all":
    evaluator.save_results("experiment_results.xlsx")
  else:
    evaluator.save_results(f"results_{args.model}.xlsx")
  evaluator.plot_model_comparison()
  print("Готово!")


if __name__ == "__main__":
  main()