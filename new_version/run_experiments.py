# КРИТИЧНО: ограничиваем потоки ДО импорта тяжёлых библиотек
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["POLARS_MAX_THREADS"] = "2"

import argparse
import gc
import time

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

from sklearn.metrics import mean_absolute_error, mean_squared_error

from baseline_and_classic import (
    NaiveForecaster,
    RegressionForecaster,
    SMAForecaster,
)
from data_pipeline import DataPipeline
from evaluate import Evaluator
from neural_models import (
    GRUForecaster,
    LSTMForecaster,
    NBEATSForecaster,
    TransformerForecaster,
)

from evaluate import bootstrap_user_ci, paired_bootstrap_diff


def parse_args():
    p = argparse.ArgumentParser(
        description="Запуск экспериментов с моделями прогнозирования"
    )
    p.add_argument(
        "--model", type=str, default="baseline",
        choices=["all", "baseline", "classic", "lstm", "gru", "transformer", "nbeats"],
    )
    p.add_argument("--max_users", type=int, default=500)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument(
        "--no_residual", action="store_true",
        help="Отключить предсказание поправки относительно SMA (прямой Softmax)",
    )
    p.add_argument(
        "--rebuild_cache", action="store_true",
        help="Пересобрать processed_data_u*.pt заново",
    )
    p.add_argument(
        "--seeds", type=int, nargs="+", default=[0],
        help="Torch seeds для нейросетей. Пример: --seeds 0 1 2",
    )
    p.add_argument(
        "--val_frac", type=float, default=0.0,
        help="Доля train, отводимая под валидацию (0 = без валидации)",
    )
    p.add_argument(
        "--patience", type=int, default=None,
        help="Early stopping patience. Работает только при --val_frac > 0",
    )
    p.add_argument("--n_boot", type=int, default=1000,
               help="Число bootstrap-итераций для CI (0 = отключить)")
    p.add_argument("--max_span_weeks", type=int, default=None)
    p.add_argument("--min_density", type=float, default=None)
    return p.parse_args()



def get_data(max_users=500, rebuild=False, max_span_weeks=None, min_density=None):
    
    cache_file = f"processed_data_u{max_users}.pt"
    if os.path.exists(cache_file) and not rebuild:
        print(f"Найден кэш данных ({cache_file}). Загрузка...")
        data = torch.load(cache_file, map_location="cpu", weights_only=True)
        if len(data) != 5:
            raise ValueError(
                f"Кэш {cache_file} старого формата ({len(data)} элементов). "
                f"Нужно 5 (добавлен test_uid_idx). Запустите с --rebuild_cache."
            )
        return data
    print("Кэш не найден. Запуск пайплайна обработки данных...")
    
    pipeline = DataPipeline(
            dataset_path="dataset", n_clusters=20,
            window_size=12, horizon=4, max_users=max_users,
            max_span_weeks=max_span_weeks, min_density=min_density,
        )
    
    data = pipeline.process()
    del pipeline
    gc.collect()
    print(f"Сохранение данных в кэш ({cache_file})...")
    torch.save(data, cache_file)
    return data


def split_train_val(train_X, train_y, val_frac):
    """Отделяет последние val_frac примеров train как валидацию.
    Примеры упорядочены по пользователям (partition_by('uid')), поэтому
    это разбиение по пользователям — утечки нет."""
    if val_frac <= 0:
        return train_X, train_y, None, None
    n_val = int(len(train_X) * val_frac)
    if n_val < 1:
        return train_X, train_y, None, None
    return (
        train_X[:-n_val], train_y[:-n_val],
        train_X[-n_val:], train_y[-n_val:],
    )


def main():
    args = parse_args()
    print(
        f"=== ЗАПУСК ЭКСПЕРИМЕНТОВ (Режим: {args.model.upper()}, "
        f"max_users={args.max_users}, epochs={args.epochs}, "
        f"seeds={args.seeds}, residual={not args.no_residual}, "
        f"val_frac={args.val_frac}, patience={args.patience}) ==="
    )

    train_X, train_y, test_X, test_y, test_uid_idx = get_data( max_users=args.max_users, rebuild=args.rebuild_cache,  max_span_weeks=args.max_span_weeks, min_density=args.min_density)
    test_y_np = test_y.numpy()
    test_uid_idx_np = test_uid_idx.numpy()
    do_boot = args.n_boot > 0 and len(test_uid_idx_np) > 0


    # helper
    def _eval_and_boot(name, y_pred):
        mae = float(mean_absolute_error(test_y_np, y_pred))
        rmse = float(np.sqrt(mean_squared_error(test_y_np, y_pred)))
        entry = {"Model": name, "MAE": mae, "RMSE": rmse}
        if do_boot:
            boot = bootstrap_user_ci(test_y_np, y_pred, test_uid_idx_np,
                                    n_boot=args.n_boot)
            entry["MAE_CI"] = f"[{boot['MAE']['ci_low']:.5f}, {boot['MAE']['ci_high']:.5f}]"
            entry["RMSE_CI"] = f"[{boot['RMSE']['ci_low']:.5f}, {boot['RMSE']['ci_high']:.5f}]"
            print(f"{name:<20} -> MAE: {mae:.5f} [{boot['MAE']['ci_low']:.5f}, {boot['MAE']['ci_high']:.5f}], "
                f"RMSE: {rmse:.5f} [{boot['RMSE']['ci_low']:.5f}, {boot['RMSE']['ci_high']:.5f}]")
        else:
            print(f"{name:<20} -> MAE: {mae:.5f}, RMSE: {rmse:.5f}")
        evaluator.results.append(entry)
        return entry

    tr_X, tr_y, val_X, val_y = split_train_val(train_X, train_y, args.val_frac)
    print(
        f"Размеры: Train={len(tr_X)}, "
        f"Val={len(val_X) if val_X is not None else 0}, Test={len(test_X)}"
    )

    os.makedirs("results", exist_ok=True)
    evaluator = Evaluator()
    per_seed_rows = []

    # --- BASELINE ---
    if args.model in ["all", "baseline"]:
        print("\n--- ТЕСТИРОВАНИЕ BASELINE ---")
        _eval_and_boot("Naive", NaiveForecaster().predict(test_X))
        sma_preds = SMAForecaster(window=8).predict(test_X)
        _eval_and_boot("SMA (W=8)", sma_preds)
        evaluator.plot_trajectory(test_y_np, sma_preds, user_idx=0, model_tag="SMA_W8")
        del sma_preds
        gc.collect()
        if args.model != "all":
            evaluator.save_results(f"results_{args.model}.xlsx")
            return

    # --- CLASSIC ---
    if args.model in ["all", "classic"]:
        print("\n--- ТЕСТИРОВАНИЕ КЛАССИЧЕСКИХ МОДЕЛЕЙ ---")
        reg = RegressionForecaster()
        reg.fit(train_X, train_y)
        reg_preds = reg.predict(test_X)
        _eval_and_boot("Linear Regression", reg_preds)
        # Симплекс-проверка LR (см. раздел 2.2 предыдущего сообщения)
        sums = reg_preds.sum(axis=1)
        print(f"LR simplex: frac_neg={(reg_preds < 0).mean():.4f}, "
            f"frac_gt1={(reg_preds > 1).mean():.4f}, "
            f"sum min/mean/max={sums.min():.3f}/{sums.mean():.3f}/{sums.max():.3f}, "
            f"frac_sum_ok={((sums > 0.99) & (sums < 1.01)).mean():.4f}")
        evaluator.plot_trajectory(test_y_np, reg_preds, user_idx=0, model_tag="Linear_Regression")
        del reg, reg_preds
        gc.collect()
        if args.model != "all":
            evaluator.save_results(f"results_{args.model}.xlsx")
            return

    # --- NEURAL ---
    input_dim = train_X.shape[2]
    seq_len = train_X.shape[1]
    output_dim = train_y.shape[1]
    use_residual = not args.no_residual

    all_models = {
        "lstm": (
            "LSTM",
            lambda: LSTMForecaster(
                input_dim, hidden_dim=48, num_layers=1, output_dim=output_dim,
                predict_residual=use_residual, sma_window=8,
            ),
        ),
        "gru": (
            "GRU",
            lambda: GRUForecaster(
                input_dim, hidden_dim=48, num_layers=1, output_dim=output_dim,
                predict_residual=use_residual, sma_window=8,
            ),
        ),
        "transformer": (
            "Transformer",
            lambda: TransformerForecaster(
                input_dim, d_model=64, nhead=4, num_layers=2,
                output_dim=output_dim, dropout=0.1,
                predict_residual=use_residual, sma_window=8,
            ),
        ),
        "nbeats": (
            "N-BEATS",
            lambda: NBEATSForecaster(
                input_dim, seq_len, hidden_dim=48, num_blocks=2,
                output_dim=output_dim,
                predict_residual=use_residual, sma_window=8,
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
        print(f"\n=== НЕЙРОСЕТЬ: {name} ===")
        seed_maes, seed_rmses = [], []

        for seed in args.seeds:
            print(f"\n--- {name} | seed={seed} ---")
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = model_fn()
            t0 = time.time()
            hist = model.fit(
                tr_X, tr_y,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                val_X=val_X, val_y=val_y,
                patience=args.patience,
                seed=seed,
            )
            train_time = time.time() - t0

            preds = model.predict(test_X, batch_size=512)
            mae = float(mean_absolute_error(test_y_np, preds))
            rmse = float(np.sqrt(mean_squared_error(test_y_np, preds)))

            epochs_run = len(hist["train"])
            final_train = hist["train"][-1]
            final_val = hist["val"][-1] if hist["val"] else None

            row = {
                    "Model": name, "Seed": seed, "MAE": mae, "RMSE": rmse,
                    "Time_s": train_time, "Epochs_run": epochs_run,
                    "Final_train_loss": final_train, "Final_val_loss": final_val,
                }
            if do_boot:
                boot = bootstrap_user_ci(test_y_np, preds, test_uid_idx_np,
                                        n_boot=args.n_boot)
                row["MAE_CI_low"] = boot["MAE"]["ci_low"]
                row["MAE_CI_high"] = boot["MAE"]["ci_high"]
                row["MAE_boot_std"] = boot["MAE"]["std"]
                row["RMSE_CI_low"] = boot["RMSE"]["ci_low"]
                row["RMSE_CI_high"] = boot["RMSE"]["ci_high"]
                row["RMSE_boot_std"] = boot["RMSE"]["std"]
                print(f"{name} (seed={seed}) -> MAE={mae:.5f} "
                    f"[{boot['MAE']['ci_low']:.5f}, {boot['MAE']['ci_high']:.5f}], "
                    f"RMSE={rmse:.5f} "
                    f"[{boot['RMSE']['ci_low']:.5f}, {boot['RMSE']['ci_high']:.5f}]")
            else:
                print(
                    f"{name} (seed={seed}) -> MAE={mae:.5f}, RMSE={rmse:.5f}, "
                    f"epochs={epochs_run}, time={train_time:.1f}s"
                )

            seed_maes.append(mae)
            seed_rmses.append(rmse)
            per_seed_rows.append(row)

            # История loss
            hist_df = pd.DataFrame({
                "epoch": np.arange(1, epochs_run + 1),
                "train_loss": hist["train"],
            })
            if hist["val"]:
                hist_df["val_loss"] = hist["val"]
            hist_df.to_csv(
                f"results/loss_history_{name.lower()}_seed{seed}.csv",
                index=False,
            )

            # График траектории — только для первого seed
            if seed == args.seeds[0]:
                evaluator.plot_trajectory(test_y_np, preds, user_idx=0, model_tag=name)

            del model, preds
            gc.collect()

        # Агрегированные метрики
        if len(args.seeds) > 1:
            m_mean = float(np.mean(seed_maes))
            m_std = float(np.std(seed_maes, ddof=1))
            r_mean = float(np.mean(seed_rmses))
            r_std = float(np.std(seed_rmses, ddof=1))
            evaluator.results.append({
                "Model": f"{name} (n={len(args.seeds)})",
                "MAE": f"{m_mean:.5f} ± {m_std:.5f}",
                "RMSE": f"{r_mean:.5f} ± {r_std:.5f}",
            })
            print(
                f"\n{name} aggregated: MAE={m_mean:.5f}±{m_std:.5f}, "
                f"RMSE={r_mean:.5f}±{r_std:.5f}"
            )
        else:  # len(args.seeds) == 1
            entry = {"Model": name, "MAE": seed_maes[0], "RMSE": seed_rmses[0]}
            if per_seed_rows and "MAE_CI_low" in per_seed_rows[-1]:
                entry["MAE_CI"] = (
                    f"[{per_seed_rows[-1]['MAE_CI_low']:.5f}, "
                    f"{per_seed_rows[-1]['MAE_CI_high']:.5f}]"
                )
                entry["RMSE_CI"] = (
                    f"[{per_seed_rows[-1]['RMSE_CI_low']:.5f}, "
                    f"{per_seed_rows[-1]['RMSE_CI_high']:.5f}]"
                )
            evaluator.results.append(entry)

    print("\n=== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ===")
    if args.model == "all":
        evaluator.save_results("experiment_results.xlsx")
    else:
        evaluator.save_results(f"results_{args.model}.xlsx")

    if per_seed_rows:
        pd.DataFrame(per_seed_rows).to_excel(
            "results/experiment_per_seed.xlsx", index=False
        )
        print("Сохранено: results/experiment_per_seed.xlsx")

    evaluator.plot_model_comparison()
    print("Готово!")


if __name__ == "__main__":
    main()