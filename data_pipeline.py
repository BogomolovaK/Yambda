import os
import gc
import random
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from sklearn.cluster import MiniBatchKMeans


class DataPipeline:
    def __init__(self, dataset_path, n_clusters=20, window_size=12, horizon=4, max_users=500):
        self.dataset_path = dataset_path
        self.n_clusters = n_clusters
        self.window_size = window_size
        self.horizon = horizon
        self.max_users = max_users
        self.device = torch.device("cpu")

    def _cluster_embeddings_low_ram(self, emb_path, batch_size=8192, fit_sample_limit=80000):
        """
        Потоково читает embeddings.parquet через PyArrow батчами,
        обучает MiniBatchKMeans без выгрузки всей матрицы в RAM
        и возвращает DataFrame (item_id, genre).
        """
        pf = pq.ParquetFile(emb_path)
        total_rows = pf.metadata.num_rows

        kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=2048,
            random_state=42,
            n_init=1,
        )

        # 1. Обучаем кластеризатор батчами (ограничиваем fit_sample_limit для скорости и стабильности)
        fitted_rows = 0
        for batch in pf.iter_batches(batch_size=batch_size, columns=["normalized_embed"]):
            col = batch.column(0)
            # Преобразуем только текущий маленький батч
            arr = np.asarray(col.to_pylist(), dtype=np.float32)
            if len(arr) == 0:
                continue
            kmeans.partial_fit(arr)
            fitted_rows += len(arr)
            del arr, col, batch
            if fitted_rows >= fit_sample_limit:
                break

        gc.collect()

        # 2. Предсказываем кластеры батчами и собираем компактные массивы item_id и genre (int16)
        item_chunks = []
        genre_chunks = []

        for batch in pf.iter_batches(batch_size=batch_size, columns=["item_id", "normalized_embed"]):
            ids = batch.column(0).to_numpy(zero_copy_only=False)
            vecs = np.asarray(batch.column(1).to_pylist(), dtype=np.float32)
            labels = kmeans.predict(vecs).astype(np.int16)

            item_chunks.append(ids)
            genre_chunks.append(labels)
            del vecs, labels, batch

        del kmeans, pf
        gc.collect()

        item_ids = np.concatenate(item_chunks) if item_chunks else np.array([], dtype=np.int64)
        genres = np.concatenate(genre_chunks) if genre_chunks else np.array([], dtype=np.int16)
        del item_chunks, genre_chunks
        gc.collect()

        print(f"   Кластеризовано треков: {len(item_ids)} (всего в файле: {total_rows})")
        return pl.DataFrame({"item_id": item_ids, "genre": genres})

    def process(self):
        listens_path = os.path.join(self.dataset_path, "listens.parquet")
        emb_path = os.path.join(self.dataset_path, "embeddings.parquet")

        if not os.path.exists(listens_path) or not os.path.exists(emb_path):
            raise FileNotFoundError(f"Файлы не найдены в {self.dataset_path}.")

        print("1. Потоковая кластеризация эмбеддингов (MiniBatchKMeans)...")
        df_mapping = self._cluster_embeddings_low_ram(emb_path)
        gc.collect()

        print("2. Ленивая загрузка прослушиваний и выбор пользователей...")
        lf_listens = pl.scan_parquet(listens_path).filter(pl.col("is_organic") == 1)

        # Берем уникальных пользователей в потоковом режиме
        unique_users = (
            lf_listens.select("uid")
            .unique()
            .collect(engine="streaming")["uid"]
            .to_list()
        )

        if len(unique_users) > self.max_users:
            random.seed(42)
            selected_users = random.sample(unique_users, self.max_users)
        else:
            selected_users = unique_users

        del unique_users
        gc.collect()

        print(f"   Выбрано пользователей: {len(selected_users)}")
        lf_listens = lf_listens.filter(pl.col("uid").is_in(selected_users))

        print("3. Объединение с жанрами и агрегация по неделям...")
        lf_merged = lf_listens.join(df_mapping.lazy(), on="item_id", how="inner")

        # 1 неделя = 7 * 24 * 60 * 60 / 5 = 120 960 интервалов по 5 секунд
        lf_merged = lf_merged.with_columns(
            (pl.col("timestamp") // 120960).cast(pl.Int32).alias("week")
        )

        lf_grouped = lf_merged.group_by(["uid", "week", "genre"]).agg(
            pl.len().cast(pl.Int32).alias("count")
        )

        df_grouped = lf_grouped.collect(engine="streaming")
        del lf_listens, lf_merged, lf_grouped, df_mapping, selected_users
        gc.collect()

        print("4. Построение матрицы долей...")
        df_pivot = df_grouped.pivot(
            values="count",
            index=["uid", "week"],
            on="genre",
        ).fill_null(0)

        del df_grouped
        gc.collect()

        genre_cols = [str(i) for i in range(self.n_clusters)]
        for col in genre_cols:
            if col not in df_pivot.columns:
                df_pivot = df_pivot.with_columns(pl.lit(0, dtype=pl.Int32).alias(col))

        df_pivot = df_pivot.with_columns(
            pl.sum_horizontal(genre_cols).alias("total_listens")
        ).filter(pl.col("total_listens") > 0)

        df_pivot = df_pivot.with_columns([
            (pl.col(col) / pl.col("total_listens")).cast(pl.Float32).alias(col)
            for col in genre_cols
        ])

        df_pivot = df_pivot.select(["uid", "week"] + genre_cols).sort(["uid", "week"])
        gc.collect()

        print("5. Формирование последовательностей (один проход)...")
        # Разбиваем по пользователям за один проход без повторного сканирования таблицы
        partitions = df_pivot.partition_by("uid", as_dict=True, maintain_order=True)
        del df_pivot
        gc.collect()

        user_items = list(partitions.items())
        split_idx = int(len(user_items) * 0.8)
        train_parts = user_items[:split_idx]
        test_parts = user_items[split_idx:]

        def build_xy(parts):
            X_list, y_list = [], []
            min_len = self.window_size + self.horizon
            for _, sub_df in parts:
                mat = sub_df.select(genre_cols).to_numpy().astype(np.float32, copy=False)
                if len(mat) < min_len:
                    continue
                for i in range(len(mat) - min_len + 1):
                    X_list.append(mat[i : i + self.window_size])
                    y_list.append(mat[i + min_len - 1])
            if not X_list:
                return np.empty((0, self.window_size, self.n_clusters), dtype=np.float32), np.empty((0, self.n_clusters), dtype=np.float32)
            return np.stack(X_list).astype(np.float32), np.stack(y_list).astype(np.float32)

        train_X, train_y = build_xy(train_parts)
        test_X, test_y = build_xy(test_parts)

        del partitions, user_items, train_parts, test_parts
        gc.collect()

        print(f"Итого: Train={len(train_X)}, Test={len(test_X)}")

        if len(train_X) == 0:
            raise ValueError("Не удалось создать последовательности. Увеличьте max_users или уменьшите window_size.")

        return (
            torch.from_numpy(train_X),
            torch.from_numpy(train_y),
            torch.from_numpy(test_X),
            torch.from_numpy(test_y),
        )
