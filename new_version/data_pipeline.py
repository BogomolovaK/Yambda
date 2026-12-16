import os
import gc
import random
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from sklearn.cluster import MiniBatchKMeans


class DataPipeline:
    def __init__(self, dataset_path, n_clusters=20, window_size=12, horizon=4,
                 max_users=500, max_span_weeks=None, min_density=None):
        # === FIX: добавлены опциональные фильтры ===
        self.dataset_path = dataset_path
        self.n_clusters = n_clusters
        self.window_size = window_size
        self.horizon = horizon
        self.max_users = max_users
        self.max_span_weeks = max_span_weeks   # напр. 52 — отсечь слишком длинные истории
        self.min_density = min_density         # напр. 0.3 — доля активных недель
        self.device = torch.device("cpu")

    def _cluster_embeddings_low_ram(self, emb_path, batch_size=8192, fit_sample_limit=None):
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
            n_init=3,
        )

        fitted_rows = 0
        for batch in pf.iter_batches(batch_size=batch_size, columns=["normalized_embed"]):
            col = batch.column(0)
            arr = np.asarray(col.to_pylist(), dtype=np.float32)
            if len(arr) == 0:
                continue
            kmeans.partial_fit(arr)
            fitted_rows += len(arr)
            del arr, col, batch
            if fit_sample_limit is not None and fitted_rows >= fit_sample_limit:
                break

        gc.collect()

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

    # === FIX: новый метод — реиндексация на полную недельную сетку ===
    def _reindex_full_weeks(self, df_pivot, genre_cols):
        """
        Строит полную недельную сетку [week_min; week_max] для каждого пользователя,
        пропущенные недели заполняет нулями по всем псевдожанрам.
        Нормирует только недели с активностью (total > 0); нулевые остаются нулевыми.
        """
        print("4a. Реиндексация на полную недельную сетку (fix пропущенных недель)...")
        min_weeks = self.window_size + self.horizon

        user_range = (
            df_pivot.group_by("uid")
            .agg([
                pl.col("week").min().alias("week_min"),
                pl.col("week").max().alias("week_max"),
            ])
            .with_columns((pl.col("week_max") - pl.col("week_min") + 1).alias("span"))
        )

        n_before = user_range.height
        cond = pl.col("span") >= min_weeks
        if self.max_span_weeks is not None:
            cond = cond & (pl.col("span") <= self.max_span_weeks)
        user_range = user_range.filter(cond).drop("span")
        n_after = user_range.height

        print(f"   Пользователей с span >= {min_weeks} недель: {n_after} из {n_before}")
        if n_after == 0:
            raise ValueError(f"Не осталось пользователей с span >= {min_weeks}.")

        full_grid = (
            user_range
            .with_columns(
                pl.int_ranges(pl.col("week_min"), pl.col("week_max") + 1).alias("week")
            )
            .explode("week")
            .with_columns(pl.col("week").cast(pl.Int32))
            .drop(["week_min", "week_max"])
        )

        df = (
            full_grid
            .join(df_pivot, on=["uid", "week"], how="left")
            .with_columns([pl.col(c).cast(pl.Float32).fill_null(0.0) for c in genre_cols])
            .sort(["uid", "week"])
        )

        # Нормировка только недель с активностью; нулевые остаются нулевыми
        df = df.with_columns(pl.sum_horizontal(genre_cols).alias("_total"))
        df = df.with_columns([
            pl.when(pl.col("_total") > 0)
                .then(pl.col(c) / pl.col("_total"))
                .otherwise(pl.lit(0.0))
                .cast(pl.Float32)
                .alias(c)
            for c in genre_cols
        ]).drop("_total")

        df = df.select(["uid", "week"] + genre_cols).sort(["uid", "week"])

        # Верификация: соседние недели пользователя должны отличаться ровно на 1
        gaps = (
            df.with_columns(
                (pl.col("week") - pl.col("week").shift(1).over("uid")).alias("_gap")
            )["_gap"].drop_nulls()
        )
        max_gap = int(gaps.max()) if len(gaps) > 0 else 0
        n_gaps = int((gaps > 1).sum()) if len(gaps) > 0 else 0

        n_rows = df.height
        n_zero = int((df.select(genre_cols).sum_horizontal() == 0).sum())
        print(f"   После реиндексации: rows={n_rows}, max_gap={max_gap}, "
              f"gaps>1={n_gaps}, zero_weeks={n_zero} "
              f"({100 * n_zero / max(n_rows, 1):.1f}%)")
        assert max_gap <= 1, f"Reindex failed: max gap = {max_gap}"

        if self.min_density is not None:
            dense_uids = (
                df.group_by("uid")
                .agg((pl.sum_horizontal(genre_cols) > 0).mean().alias("_dens"))
                .filter(pl.col("_dens") >= self.min_density)["uid"]
            )
            n0 = df["uid"].n_unique()
            df = df.filter(pl.col("uid").is_in(dense_uids))
            n1 = df["uid"].n_unique()
            print(f"   Фильтр плотности >= {self.min_density}: {n1} из {n0} пользователей")

        return df

    def process(self):
        listens_path = os.path.join(self.dataset_path, "listens.parquet")
        emb_path = os.path.join(self.dataset_path, "embeddings.parquet")

        if not os.path.exists(listens_path) or not os.path.exists(emb_path):
            raise FileNotFoundError(f"Файлы не найдены в {self.dataset_path}.")

        print("1. Потоковая кластеризация эмбеддингов (MiniBatchKMeans)...")
        df_mapping = self._cluster_embeddings_low_ram(emb_path, fit_sample_limit=None)
        gc.collect()

        print("2. Ленивая загрузка прослушиваний и выбор пользователей...")
        lf_listens = pl.scan_parquet(listens_path).filter(pl.col("is_organic") == 1)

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

        # === FIX: заменяет старый блок filter(total_listens > 0) + нормировка ===
        # Старый код удалял пропущенные недели. Новый — реиндексирует на полную
        # сетку и нормирует только активные недели.
        df_pivot = self._reindex_full_weeks(df_pivot, genre_cols)
        gc.collect()

        print("5. Формирование последовательностей (один проход)...")
        partitions = df_pivot.partition_by("uid", as_dict=True, maintain_order=True)
        del df_pivot
        gc.collect()

        user_items = list(partitions.items())
        split_idx = int(len(user_items) * 0.8)
        train_parts = user_items[:split_idx]
        test_parts = user_items[split_idx:]

        def build_xy(parts):
            X_list, y_list, uid_list = [], [], []
            min_len = self.window_size + self.horizon
            for uid, sub_df in parts:
                mat = sub_df.select(genre_cols).to_numpy().astype(np.float32, copy=False)
                if len(mat) < min_len:
                    continue
                for i in range(len(mat) - min_len + 1):
                    X_list.append(mat[i : i + self.window_size])
                    y_list.append(mat[i + min_len - 1])
                    uid_list.append(uid)
            if not X_list:
                return (
                    np.empty((0, self.window_size, self.n_clusters), dtype=np.float32),
                    np.empty((0, self.n_clusters), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                )
            return (
                np.stack(X_list).astype(np.float32),
                np.stack(y_list).astype(np.float32),
                np.asarray(uid_list, dtype=np.int64),
            )

        train_X, train_y, train_uids = build_xy(train_parts)
        test_X, test_y, test_uids = build_xy(test_parts)

        # === FIX: компактный индекс пользователя для bootstrap ===
        # np.unique(..., return_inverse=True) → 0..U-1, без пропусков
        if len(test_uids) > 0:
            _, test_uid_idx = np.unique(test_uids, return_inverse=True)
        else:
            test_uid_idx = np.empty((0,), dtype=np.int64)
        test_uid_idx = test_uid_idx.astype(np.int64)
        print(f"   Тестовых пользователей: {int(test_uid_idx.max()) + 1 if len(test_uid_idx) else 0}")

        del partitions, user_items, train_parts, test_parts, train_uids, test_uids
        gc.collect()

        print(f"Итого: Train={len(train_X)}, Test={len(test_X)}")


        if len(train_X) == 0:
            raise ValueError(
                "Не удалось создать последовательности. Увеличьте max_users "
                "или уменьшите window_size."
            )

        return (
            torch.from_numpy(train_X),
            torch.from_numpy(train_y),
            torch.from_numpy(test_X),
            torch.from_numpy(test_y),
            torch.from_numpy(test_uid_idx),
        )