from __future__ import annotations

import importlib
import json
import os
import random
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BENCHMARK_WORKSPACE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().resolve()
DEFAULT_DATASET_PATH = Path("/kaggle/input/datasets/hamza277/serverless-coldstart-benchmarks/dataset")
FALLBACK_DATASET_PATH = BENCHMARK_WORKSPACE / "dataset"
BENCHMARK_DATASET_ENV = "BENCHMARK_DATASET_PATH"


def _find_benchmark_dataset_root(base_path: Path) -> Path | None:
    required_dirs = ("express", "fastify", "hono")
    if not base_path.exists():
        return None
    if base_path.is_file():
        base_path = base_path.parent
    if all((base_path / name).is_dir() for name in required_dirs):
        return base_path
    for express_dir in base_path.rglob("express"):
        parent = express_dir.parent
        if all((parent / name).is_dir() for name in required_dirs):
            return parent
    return None


def resolve_dataset_path() -> Path:
    env_path = os.getenv(BENCHMARK_DATASET_ENV, "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file() and candidate.suffix.lower() == ".zip":
            extract_root = Path("/kaggle/working/serverless_coldstart_benchmarks")
            extract_root.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(candidate, "r") as archive:
                archive.extractall(extract_root)
            found = _find_benchmark_dataset_root(extract_root)
            if found is not None:
                return found
            raise FileNotFoundError(
                f"Zip extracted but benchmark dataset root not found under {extract_root}. "
                "Expected express/fastify/hono directories."
            )
        found = _find_benchmark_dataset_root(candidate)
        if found is not None:
            return found
        raise FileNotFoundError(
            f"{BENCHMARK_DATASET_ENV} is set to '{candidate}', but benchmark dataset root was not found. "
            "Expected express/fastify/hono directories."
        )

    for fallback in (DEFAULT_DATASET_PATH, FALLBACK_DATASET_PATH, Path("/kaggle/input"), Path("/kaggle/working")):
        found = _find_benchmark_dataset_root(fallback)
        if found is not None:
            return found

    raise FileNotFoundError(
        "Could not locate benchmark dataset automatically. Set BENCHMARK_DATASET_PATH to a dataset folder or zip file."
    )


DATASET_PATH = resolve_dataset_path()
OUTPUT_DIR = Path(os.getenv("BENCHMARK_DL_OUTPUT_DIR", "/kaggle/working/benchmark_results_dl_residual_mlp"))
RANDOM_SEED = int(os.getenv("BENCHMARK_DL_RANDOM_SEED", "42"))
TRAIN_FRACTION = 0.80
TRAIN_SAMPLE_SIZE = int(os.getenv("BENCHMARK_DL_TRAIN_SAMPLE_SIZE", "300000"))
TEST_SAMPLE_SIZE = int(os.getenv("BENCHMARK_DL_TEST_SAMPLE_SIZE", "150000"))
TOP_FUNCTIONS = int(os.getenv("BENCHMARK_DL_TOP_FUNCTIONS", "100"))
VALID_FRACTION = float(os.getenv("BENCHMARK_DL_VALID_FRACTION", "0.10"))
VISUALIZATION_SAMPLE = 20_000
SELECTED_BUDGET = 0.10
BUDGETS = [0.00, 0.01, 0.02, 0.05, 0.10, 0.20]
EPOCHS = int(os.getenv("BENCHMARK_DL_EPOCHS", "20"))
BATCH_SIZE = int(os.getenv("BENCHMARK_DL_BATCH_SIZE", "4096"))
LEARNING_RATE = float(os.getenv("BENCHMARK_DL_LEARNING_RATE", "0.001"))
WEIGHT_DECAY = float(os.getenv("BENCHMARK_DL_WEIGHT_DECAY", "0.0001"))
PATIENCE = int(os.getenv("BENCHMARK_DL_PATIENCE", "4"))
HIDDEN_DIMS = tuple(
    int(x)
    for x in os.getenv("BENCHMARK_DL_HIDDEN_DIMS", "256,128,64").split(",")
    if x
)
DROPOUT = float(os.getenv("BENCHMARK_DL_DROPOUT", "0.15"))
DL_ARCH = os.getenv("BENCHMARK_DL_ARCH", "residual_mlp").lower()

CATEGORICAL_COLUMNS = ["runtime", "region", "function_bucket"]
NUMERIC_COLUMNS = [
    "memoryMB",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "log_function_frequency",
]


@dataclass
class OptimizationMetrics:
    budget_fraction: float
    baseline_mean_ms: float
    baseline_p95_ms: float
    optimized_mean_ms: float
    optimized_p95_ms: float
    total_saved_ms: float


def load_dataset(path: Path) -> pd.DataFrame:
    def normalize_epoch_seconds(series: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().mean() > 0.8:
            med = float(numeric.dropna().median()) if numeric.notna().any() else 0.0
            if med > 1e12:
                numeric = numeric / 1000.0
            return numeric.ffill().bfill().fillna(0).astype("int64")
        dt = pd.to_datetime(series, errors="coerce", utc=True)
        return (dt.view("int64") // 10**9).fillna(0).astype("int64")

    def pick_col(frame: pd.DataFrame, candidates: list[str]) -> str | None:
        lowered = {column.lower().replace(" ", "").replace("-", "").replace("_", ""): column for column in frame.columns}
        for key in candidates:
            if key in lowered:
                return lowered[key]
        return None

    def standardize_frame(frame: pd.DataFrame, region_value: str) -> pd.DataFrame:
        frame = frame.copy()
        frame = frame.drop(columns=["Unnamed: 0"], errors="ignore")

        init_col = pick_col(frame, ["initduration", "coldstartlatency", "coldstarttime"])
        iteration_col = pick_col(frame, ["iteration", "iter", "index", "seq", "sequence"])
        if init_col is not None:
            out = pd.DataFrame()
            out["functionName"] = np.full(len(frame), Path(region_value).stem, dtype=object)
            if iteration_col is None:
                out["__time__"] = np.arange(len(frame), dtype="int64")
            else:
                out["__time__"] = pd.to_numeric(frame[iteration_col], errors="coerce").fillna(0).astype("int64")
            out["latency_ms"] = pd.to_numeric(frame[init_col], errors="coerce").fillna(1.0).clip(lower=1.0)
            runtime_token = Path(region_value).stem.split("-", 1)[0]
            out["runtime"] = runtime_token if runtime_token else "benchmark-runtime"
            out["memoryMB"] = 128
            region_hint = str(Path(region_value).parent).replace("\\", "/")
            out["region"] = region_hint if region_hint not in {"", "."} else "benchmark"
            return out.dropna(subset=["functionName", "__time__", "latency_ms", "runtime", "memoryMB"])

        app_col = pick_col(frame, ["app", "application", "appid", "applicationid"])
        fn_col = pick_col(frame, ["functionname", "functionid", "funcname", "func", "function", "funcid", "fid"])
        ts_col = pick_col(frame, ["time", "timestamp", "__time__", "starttime", "requesttime", "endtimestamp", "endtime"])
        latency_col = pick_col(
            frame,
            ["latency", "latencyms", "totalcostcoldstart", "coldstartlatency", "coldstarttime", "duration"],
        )
        runtime_col = pick_col(frame, ["runtime", "language", "runtimetype"])
        memory_col = pick_col(frame, ["memorymb", "memory", "memorysize", "memorysizeinmb"])

        if fn_col is None or ts_col is None or latency_col is None:
            return pd.DataFrame()

        out = pd.DataFrame()
        if app_col is not None and fn_col is not None:
            out["functionName"] = frame[app_col].astype(str) + "::" + frame[fn_col].astype(str)
        else:
            out["functionName"] = frame[fn_col].astype(str)
        out["__time__"] = normalize_epoch_seconds(frame[ts_col])
        out["latency_ms"] = pd.to_numeric(frame[latency_col], errors="coerce").fillna(1.0).clip(lower=1.0)
        out["runtime"] = "benchmark-runtime" if runtime_col is None else frame[runtime_col].astype(str).replace("", "unknown").fillna("unknown")
        out["memoryMB"] = 128 if memory_col is None else pd.to_numeric(frame[memory_col], errors="coerce").fillna(128).clip(lower=64)
        out["region"] = region_value
        return out.dropna(subset=["functionName", "__time__", "latency_ms", "runtime", "memoryMB"])

    frames: list[pd.DataFrame] = []
    if path.is_file() and path.suffixes[-2:] == [".tar", ".gz"]:
        with tarfile.open(path, "r:gz") as archive:
            for member_name in archive.getnames():
                if not member_name.lower().endswith(".csv"):
                    continue
                with archive.extractfile(member_name) as handle:
                    raw = pd.read_csv(handle)
                frames.append(standardize_frame(raw, Path(member_name).stem))
    else:
        root = path if path.is_dir() else path.parent
        file_candidates = []
        patterns = ("*.csv", "*.csv.gz", "*.zip", "*.parquet", "*.tsv", "*.txt", "*.json", "*.part")
        framework_dirs = [root / name for name in ("express", "fastify", "hono") if (root / name).is_dir()]
        search_roots = framework_dirs if framework_dirs else [root]
        for directory in search_roots:
            for ext in patterns:
                file_candidates.extend(directory.rglob(ext))
        if not file_candidates:
            file_candidates = [f for f in root.rglob("*") if f.is_file() and "part" in f.name.lower()]

        selected_files = file_candidates

        for file_path in selected_files:
            region_name = str(file_path.relative_to(root)).replace("\\", "/")
            suffix = file_path.suffix.lower()
            suffixes = "".join(file_path.suffixes).lower()
            if suffix in {".csv", ".tsv", ".txt"} or suffixes.endswith(".csv.gz"):
                try:
                    if suffix == ".tsv":
                        raw = pd.read_csv(file_path, sep="\t", low_memory=False)
                    elif suffix == ".txt":
                        raw = pd.read_csv(file_path, low_memory=False)
                    else:
                        raw = pd.read_csv(file_path, low_memory=False)
                    frames.append(standardize_frame(raw, region_name))
                except Exception:
                    continue
            elif suffix == ".parquet":
                raw = pd.read_parquet(file_path)
                frames.append(standardize_frame(raw, region_name))
            elif suffix == ".json":
                try:
                    raw = pd.read_json(file_path, lines=True)
                    frames.append(standardize_frame(raw, region_name))
                except ValueError:
                    continue
            elif suffix == ".zip":
                with zipfile.ZipFile(file_path, "r") as archive:
                    members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
                    cold_members = [m for m in members if "cold" in m.lower()]
                    chosen_members = cold_members if cold_members else members[:1]
                    for member in chosen_members:
                        with archive.open(member, "r") as handle:
                            raw = pd.read_csv(handle, low_memory=False)
                        frames.append(standardize_frame(raw, region_name))
            elif suffix == ".part":
                try:
                    raw = pd.read_csv(file_path, sep=None, engine="python", low_memory=False)
                    frames.append(standardize_frame(raw, region_name))
                except Exception:
                    continue

    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise FileNotFoundError(
            f"No compatible cold-start files found at: {path}. "
            "Expected csv/csv.gz/zip/parquet/tsv/txt/json/part files containing cold-start events."
        )

    df = pd.concat(frames, ignore_index=True)
    df["__time__"] = pd.to_numeric(df["__time__"], errors="coerce").fillna(0).astype("int64")
    df["memoryMB"] = pd.to_numeric(df["memoryMB"], errors="coerce").fillna(128).clip(lower=64).astype("int32")
    df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce").fillna(1.0).clip(lower=1.0)

    timestamps = pd.to_datetime(df["__time__"], unit="s", utc=True)
    hours = timestamps.dt.hour.to_numpy()
    weekdays = timestamps.dt.dayofweek.to_numpy()
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    df["weekday_sin"] = np.sin(2 * np.pi * weekdays / 7.0)
    df["weekday_cos"] = np.cos(2 * np.pi * weekdays / 7.0)

    df = df.sort_values(["__time__", "functionName"], kind="mergesort").reset_index(drop=True)
    return df


def add_function_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    function_counts = train_df["functionName"].value_counts()
    top_functions = set(function_counts.head(TOP_FUNCTIONS).index)

    train_df = train_df.copy()
    test_df = test_df.copy()

    for frame in (train_df, test_df):
        frame["function_bucket"] = np.where(
            frame["functionName"].isin(top_functions),
            frame["functionName"],
            "__other__",
        )
        count_series = frame["functionName"].map(function_counts).fillna(1.0)
        frame["log_function_frequency"] = np.log1p(count_series.astype("float64"))

    return train_df, test_df


def sample_frame(frame: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if len(frame) <= sample_size:
        return frame.copy()
    return frame.sample(n=sample_size, random_state=RANDOM_SEED).copy()


def regression_metrics(actual_ms: np.ndarray, predicted_ms: np.ndarray) -> dict[str, float]:
    return {
        "mae_ms": float(mean_absolute_error(actual_ms, predicted_ms)),
        "rmse_ms": float(np.sqrt(mean_squared_error(actual_ms, predicted_ms))),
        "r2": float(r2_score(actual_ms, predicted_ms)),
        "mape_percent": float(
            np.mean(np.abs((actual_ms - predicted_ms) / np.maximum(actual_ms, 1.0))) * 100.0
        ),
    }


def summarize_latency(values_ms: np.ndarray) -> dict[str, float]:
    return {
        "mean_ms": float(np.mean(values_ms)),
        "median_ms": float(np.median(values_ms)),
        "p95_ms": float(np.percentile(values_ms, 95)),
        "p99_ms": float(np.percentile(values_ms, 99)),
    }


def simulate_policy(
    actual_ms: np.ndarray,
    ranking_signal: np.ndarray,
    budget_fraction: float,
    floor_ms: float,
) -> OptimizationMetrics:
    baseline_mean = float(np.mean(actual_ms))
    baseline_p95 = float(np.percentile(actual_ms, 95))

    if budget_fraction <= 0.0:
        return OptimizationMetrics(
            budget_fraction=budget_fraction,
            baseline_mean_ms=baseline_mean,
            baseline_p95_ms=baseline_p95,
            optimized_mean_ms=baseline_mean,
            optimized_p95_ms=baseline_p95,
            total_saved_ms=0.0,
        )

    budget_count = max(1, int(len(actual_ms) * budget_fraction))
    selected_idx = np.argpartition(ranking_signal, -budget_count)[-budget_count:]

    optimized = actual_ms.copy()
    optimized[selected_idx] = floor_ms
    saved_ms = actual_ms[selected_idx] - floor_ms

    return OptimizationMetrics(
        budget_fraction=budget_fraction,
        baseline_mean_ms=baseline_mean,
        baseline_p95_ms=baseline_p95,
        optimized_mean_ms=float(np.mean(optimized)),
        optimized_p95_ms=float(np.percentile(optimized, 95)),
        total_saved_ms=float(np.sum(saved_ms)),
    )


def average_random_policy(
    actual_ms: np.ndarray,
    budget_fraction: float,
    floor_ms: float,
    repeats: int = 8,
) -> OptimizationMetrics:
    rng = np.random.default_rng(RANDOM_SEED)
    runs: list[OptimizationMetrics] = []
    for _ in range(repeats):
        runs.append(simulate_policy(actual_ms, rng.random(len(actual_ms)), budget_fraction, floor_ms))

    return OptimizationMetrics(
        budget_fraction=budget_fraction,
        baseline_mean_ms=runs[0].baseline_mean_ms,
        baseline_p95_ms=runs[0].baseline_p95_ms,
        optimized_mean_ms=float(np.mean([item.optimized_mean_ms for item in runs])),
        optimized_p95_ms=float(np.mean([item.optimized_p95_ms for item in runs])),
        total_saved_ms=float(np.mean([item.total_saved_ms for item in runs])),
    )


def metrics_to_dict(metrics: OptimizationMetrics) -> dict[str, float]:
    return {
        "budget_fraction": metrics.budget_fraction,
        "baseline_mean_ms": metrics.baseline_mean_ms,
        "baseline_p95_ms": metrics.baseline_p95_ms,
        "optimized_mean_ms": metrics.optimized_mean_ms,
        "optimized_p95_ms": metrics.optimized_p95_ms,
        "total_saved_ms": metrics.total_saved_ms,
    }


def load_torch_modules():
    try:
        torch = importlib.import_module("torch")
        nn = importlib.import_module("torch.nn")
        data_utils = importlib.import_module("torch.utils.data")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyTorch is required for this deep learning script. On Kaggle it is usually preinstalled. "
            "If needed, install it first."
        ) from exc
    return torch, nn, data_utils


def build_category_maps(train_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for column in CATEGORICAL_COLUMNS:
        categories = sorted(train_df[column].astype(str).unique().tolist())
        mapping = {"__unknown__": 0}
        mapping.update({value: idx + 1 for idx, value in enumerate(categories)})
        maps[column] = mapping
    return maps


def apply_category_maps(frame: pd.DataFrame, maps: dict[str, dict[str, int]]) -> np.ndarray:
    encoded = []
    for column in CATEGORICAL_COLUMNS:
        mapping = maps[column]
        values = frame[column].astype(str).map(mapping).fillna(0).astype("int64").to_numpy()
        encoded.append(values)
    return np.stack(encoded, axis=1)


def fit_numeric_scaler(train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    means = train_df[NUMERIC_COLUMNS].mean().to_numpy(dtype="float32")
    stds = train_df[NUMERIC_COLUMNS].std(ddof=0).replace(0, 1.0).to_numpy(dtype="float32")
    stds = np.where(stds == 0, 1.0, stds)
    return means, stds


def transform_numeric(frame: pd.DataFrame, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    values = frame[NUMERIC_COLUMNS].to_numpy(dtype="float32")
    return ((values - means) / stds).astype("float32")


def split_train_valid(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_count = max(1, int(len(frame) * VALID_FRACTION))
    shuffled = frame.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    valid_df = shuffled.iloc[:valid_count].copy()
    train_df = shuffled.iloc[valid_count:].copy()
    return train_df, valid_df


def create_dataloaders(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    category_maps: dict[str, dict[str, int]],
    numeric_means: np.ndarray,
    numeric_stds: np.ndarray,
):
    torch, _, data_utils = load_torch_modules()

    def build_dataset(frame: pd.DataFrame):
        cat = torch.tensor(apply_category_maps(frame, category_maps), dtype=torch.long)
        num = torch.tensor(transform_numeric(frame, numeric_means, numeric_stds), dtype=torch.float32)
        target_log = torch.tensor(np.log1p(frame["latency_ms"].to_numpy(dtype="float32")), dtype=torch.float32)
        target_ms = torch.tensor(frame["latency_ms"].to_numpy(dtype="float32"), dtype=torch.float32)
        return data_utils.TensorDataset(cat, num, target_log, target_ms)

    train_dataset = build_dataset(train_df)
    valid_dataset = build_dataset(valid_df)
    test_dataset = build_dataset(test_df)

    use_cuda = torch.cuda.is_available()
    train_loader = data_utils.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    eval_batch_size = min(BATCH_SIZE * 2, max(BATCH_SIZE, 8192))
    valid_loader = data_utils.DataLoader(
        valid_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )
    test_loader = data_utils.DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    return train_loader, valid_loader, test_loader


def build_model(category_maps: dict[str, dict[str, int]], numeric_dim: int):
    torch, nn, _ = load_torch_modules()

    embedding_specs: list[tuple[int, int]] = []
    for column in CATEGORICAL_COLUMNS:
        cardinality = len(category_maps[column])
        embedding_dim = min(32, max(4, round(1.6 * (cardinality ** 0.25))))
        embedding_specs.append((cardinality, embedding_dim))

    class TabularEmbeddingRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = nn.ModuleList(
                [nn.Embedding(cardinality, emb_dim) for cardinality, emb_dim in embedding_specs]
            )
            embedded_dim = sum(emb_dim for _, emb_dim in embedding_specs)
            input_dim = embedded_dim + numeric_dim

            layers = []
            current_dim = input_dim
            for hidden_dim in HIDDEN_DIMS:
                layers.extend(
                    [
                        nn.Linear(current_dim, hidden_dim),
                        nn.BatchNorm1d(hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(DROPOUT),
                    ]
                )
                current_dim = hidden_dim
            layers.append(nn.Linear(current_dim, 1))
            self.mlp = nn.Sequential(*layers)

        def forward(self, x_cat, x_num):
            embedded = [embedding(x_cat[:, idx]) for idx, embedding in enumerate(self.embeddings)]
            features = torch.cat(embedded + [x_num], dim=1)
            return self.mlp(features).squeeze(1)

    class TabularWideDeepRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = nn.ModuleList(
                [nn.Embedding(cardinality, emb_dim) for cardinality, emb_dim in embedding_specs]
            )
            embedded_dim = sum(emb_dim for _, emb_dim in embedding_specs)
            input_dim = embedded_dim + numeric_dim

            layers = []
            current_dim = input_dim
            for hidden_dim in HIDDEN_DIMS:
                layers.extend(
                    [
                        nn.Linear(current_dim, hidden_dim),
                        nn.BatchNorm1d(hidden_dim),
                        nn.ReLU(),
                        nn.Dropout(DROPOUT),
                    ]
                )
                current_dim = hidden_dim
            layers.append(nn.Linear(current_dim, 1))
            self.deep = nn.Sequential(*layers)
            self.wide = nn.Linear(input_dim, 1)

        def forward(self, x_cat, x_num):
            embedded = [embedding(x_cat[:, idx]) for idx, embedding in enumerate(self.embeddings)]
            features = torch.cat(embedded + [x_num], dim=1)
            return (self.deep(features) + self.wide(features)).squeeze(1)

    class ResidualBlock(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.layer = nn.Sequential(
                nn.Linear(width, width),
                nn.LayerNorm(width),
                nn.ReLU(),
                nn.Dropout(DROPOUT),
                nn.Linear(width, width),
                nn.LayerNorm(width),
            )
            self.activation = nn.ReLU()

        def forward(self, x):
            return self.activation(x + self.layer(x))

    class ResidualTabularRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = nn.ModuleList(
                [nn.Embedding(cardinality, emb_dim) for cardinality, emb_dim in embedding_specs]
            )
            embedded_dim = sum(emb_dim for _, emb_dim in embedding_specs)
            input_dim = embedded_dim + numeric_dim
            width = HIDDEN_DIMS[0] if len(HIDDEN_DIMS) > 0 else 128
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, width),
                nn.LayerNorm(width),
                nn.ReLU(),
            )
            self.blocks = nn.ModuleList([ResidualBlock(width) for _ in range(max(2, len(HIDDEN_DIMS)))])
            self.head = nn.Sequential(
                nn.Dropout(DROPOUT),
                nn.Linear(width, max(32, width // 2)),
                nn.ReLU(),
                nn.Linear(max(32, width // 2), 1),
            )

        def forward(self, x_cat, x_num):
            embedded = [embedding(x_cat[:, idx]) for idx, embedding in enumerate(self.embeddings)]
            features = torch.cat(embedded + [x_num], dim=1)
            hidden = self.input_proj(features)
            for block in self.blocks:
                hidden = block(hidden)
            return self.head(hidden).squeeze(1)

    if DL_ARCH in {"embedding_mlp", "embedding", "mlp"}:
        model = TabularEmbeddingRegressor()
        algorithm_name = "Embedding-based Tabular Neural Network"
        arch_name = "embedding_mlp"
    elif DL_ARCH in {"wide_deep", "widedeep"}:
        model = TabularWideDeepRegressor()
        algorithm_name = "Wide & Deep Tabular Neural Network"
        arch_name = "wide_deep"
    elif DL_ARCH in {"residual", "residual_mlp", "resnet"}:
        model = ResidualTabularRegressor()
        algorithm_name = "Residual Tabular Neural Network"
        arch_name = "residual_mlp"
    else:
        raise ValueError(
            "Unsupported BENCHMARK_DL_ARCH value. Supported: embedding_mlp, wide_deep, residual_mlp."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model_info = {
        "algorithm": algorithm_name,
        "architecture": arch_name,
        "backend": "pytorch",
        "accelerator": str(device),
        "hidden_dims": list(HIDDEN_DIMS),
        "dropout": DROPOUT,
    }
    return model, device, model_info


def evaluate_model(model, data_loader, device):
    torch, _, _ = load_torch_modules()
    model.eval()
    total_loss = 0.0
    actual_ms_chunks = []
    predicted_ms_chunks = []
    criterion = torch.nn.SmoothL1Loss()

    with torch.no_grad():
        for x_cat, x_num, y_log, y_ms in data_loader:
            x_cat = x_cat.to(device, non_blocking=True)
            x_num = x_num.to(device, non_blocking=True)
            y_log = y_log.to(device, non_blocking=True)

            predictions_log = model(x_cat, x_num)
            loss = criterion(predictions_log, y_log)
            total_loss += float(loss.item()) * len(x_cat)

            predictions_ms = torch.expm1(predictions_log).clamp(min=1.0)
            predicted_ms_chunks.append(predictions_ms.cpu().numpy())
            actual_ms_chunks.append(y_ms.numpy())

    actual_ms = np.concatenate(actual_ms_chunks)
    predicted_ms = np.concatenate(predicted_ms_chunks)
    mean_loss = total_loss / max(1, len(data_loader.dataset))
    return mean_loss, actual_ms, predicted_ms


def train_model(model, train_loader, valid_loader, device):
    torch, _, _ = load_torch_modules()
    criterion = torch.nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_state = None
    best_valid_loss = float("inf")
    best_epoch = 0
    history = []
    patience_left = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for x_cat, x_num, y_log, _ in train_loader:
            x_cat = x_cat.to(device, non_blocking=True)
            x_num = x_num.to(device, non_blocking=True)
            y_log = y_log.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            predictions_log = model(x_cat, x_num)
            loss = criterion(predictions_log, y_log)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(x_cat)

        train_loss = running_loss / max(1, len(train_loader.dataset))
        valid_loss, _, _ = evaluate_model(model, valid_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | train_loss={train_loss:.5f} | "
            f"valid_loss={valid_loss:.5f} | device={device}"
        )

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping triggered at epoch {epoch}. Best epoch was {best_epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    return {
        "best_valid_loss": best_valid_loss,
        "best_epoch": best_epoch,
        "history": history,
    }


def create_visualizations(
    actual_ms: np.ndarray,
    predicted_ms: np.ndarray,
    floor_ms: float,
    selected_budget_metrics: OptimizationMetrics,
    random_results: list[OptimizationMetrics],
    model_results: list[OptimizationMetrics],
    oracle_results: list[OptimizationMetrics],
    output_path: Path,
) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    viz_count = min(VISUALIZATION_SAMPLE, len(actual_ms))
    viz_idx = rng.choice(len(actual_ms), size=viz_count, replace=False)

    actual_viz = actual_ms[viz_idx]
    predicted_viz = predicted_ms[viz_idx]

    budget_count = max(1, int(len(actual_ms) * SELECTED_BUDGET))
    chosen_idx = np.argpartition(predicted_ms, -budget_count)[-budget_count:]
    optimized_at_budget = actual_ms.copy()
    optimized_at_budget[chosen_idx] = floor_ms
    optimized_viz = optimized_at_budget[viz_idx]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.scatter(actual_viz, predicted_viz, s=8, alpha=0.25, edgecolors="none")
    diagonal_max = float(max(actual_viz.max(), predicted_viz.max()))
    ax.plot([1.0, diagonal_max], [1.0, diagonal_max], color="black", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual cold start latency (ms)")
    ax.set_ylabel("Predicted cold start latency (ms)")
    ax.set_title("DL Prediction Quality on Test Sample")

    ax = axes[0, 1]
    bins = np.logspace(np.log10(max(1.0, actual_viz.min())), np.log10(max(actual_viz.max(), 2.0)), 35)
    ax.hist(actual_viz, bins=bins, alpha=0.55, label="Original cold starts")
    ax.hist(optimized_viz, bins=bins, alpha=0.55, label=f"After DL prewarming ({int(SELECTED_BUDGET * 100)}%)")
    ax.set_xscale("log")
    ax.set_xlabel("Cold start latency (ms)")
    ax.set_ylabel("Event count")
    ax.set_title("Latency Distribution Shift")
    ax.legend()

    ax = axes[1, 0]
    budget_pct = [result.budget_fraction * 100 for result in model_results]
    ax.plot(
        budget_pct,
        [result.baseline_mean_ms for result in model_results],
        linestyle="--",
        color="gray",
        label="No optimization",
    )
    ax.plot(budget_pct, [result.optimized_mean_ms for result in random_results], marker="o", label="Random prewarming")
    ax.plot(budget_pct, [result.optimized_mean_ms for result in model_results], marker="o", label="DL-guided prewarming")
    ax.plot(budget_pct, [result.optimized_mean_ms for result in oracle_results], marker="o", label="Oracle upper bound")
    ax.set_xlabel("Prewarmed event budget (%)")
    ax.set_ylabel("Mean cold start latency (ms)")
    ax.set_title("Average Latency vs. Prewarming Budget")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(
        budget_pct,
        [result.baseline_p95_ms for result in model_results],
        linestyle="--",
        color="gray",
        label="No optimization",
    )
    ax.plot(budget_pct, [result.optimized_p95_ms for result in random_results], marker="o", label="Random prewarming")
    ax.plot(budget_pct, [result.optimized_p95_ms for result in model_results], marker="o", label="DL-guided prewarming")
    ax.plot(budget_pct, [result.optimized_p95_ms for result in oracle_results], marker="o", label="Oracle upper bound")
    ax.set_xlabel("Prewarmed event budget (%)")
    ax.set_ylabel("P95 cold start latency (ms)")
    ax.set_title("Tail Latency vs. Prewarming Budget")
    ax.legend()

    mean_reduction = (
        (selected_budget_metrics.baseline_mean_ms - selected_budget_metrics.optimized_mean_ms)
        / selected_budget_metrics.baseline_mean_ms
        * 100.0
    )
    p95_reduction = (
        (selected_budget_metrics.baseline_p95_ms - selected_budget_metrics.optimized_p95_ms)
        / selected_budget_metrics.baseline_p95_ms
        * 100.0
    )
    fig.suptitle(
        (
            "Serverless Cold Start Benchmarks (DL Prediction-Guided Prewarming)\n"
            f"Warm floor={floor_ms:.1f} ms, {int(SELECTED_BUDGET * 100)}% budget, "
            f"mean reduction={mean_reduction:.1f}%, p95 reduction={p95_reduction:.1f}%"
        ),
        fontsize=13,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    torch, _, _ = load_torch_modules()
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    dataset = load_dataset(DATASET_PATH)
    split_index = int(len(dataset) * TRAIN_FRACTION)
    train_df = dataset.iloc[:split_index].copy()
    test_df = dataset.iloc[split_index:].copy()
    train_df, test_df = add_function_features(train_df, test_df)

    train_sample = sample_frame(train_df, TRAIN_SAMPLE_SIZE)
    test_sample = sample_frame(test_df, TEST_SAMPLE_SIZE)
    train_fit_df, valid_df = split_train_valid(train_sample)

    category_maps = build_category_maps(train_fit_df)
    numeric_means, numeric_stds = fit_numeric_scaler(train_fit_df)
    train_loader, valid_loader, test_loader = create_dataloaders(
        train_fit_df,
        valid_df,
        test_sample,
        category_maps,
        numeric_means,
        numeric_stds,
    )

    model, device, model_info = build_model(category_maps, len(NUMERIC_COLUMNS))
    print(
        f"Training {model_info['algorithm']} on {model_info['accelerator']} | "
        f"train_rows={len(train_fit_df)} | valid_rows={len(valid_df)} | test_rows={len(test_sample)}"
    )
    training_summary = train_model(model, train_loader, valid_loader, device)

    test_loss, actual_test_ms, predicted_test_ms = evaluate_model(model, test_loader, device)
    baseline_predictor = np.full_like(actual_test_ms, fill_value=float(np.median(train_fit_df["latency_ms"])))
    regression_summary = {
        "deep_learning_model": regression_metrics(actual_test_ms, predicted_test_ms),
        "median_baseline": regression_metrics(actual_test_ms, baseline_predictor),
    }

    warm_floor_ms = float(np.percentile(train_fit_df["latency_ms"], 1))

    random_results: list[OptimizationMetrics] = []
    model_results: list[OptimizationMetrics] = []
    oracle_results: list[OptimizationMetrics] = []
    for budget in BUDGETS:
        random_results.append(average_random_policy(actual_test_ms, budget, warm_floor_ms))
        model_results.append(simulate_policy(actual_test_ms, predicted_test_ms, budget, warm_floor_ms))
        oracle_results.append(simulate_policy(actual_test_ms, actual_test_ms, budget, warm_floor_ms))

    selected_metrics = next(
        result for result in model_results if abs(result.budget_fraction - SELECTED_BUDGET) < 1e-12
    )

    plot_path = OUTPUT_DIR / "optimization_summary_dl.png"
    create_visualizations(
        actual_ms=actual_test_ms,
        predicted_ms=predicted_test_ms,
        floor_ms=warm_floor_ms,
        selected_budget_metrics=selected_metrics,
        random_results=random_results,
        model_results=model_results,
        oracle_results=oracle_results,
        output_path=plot_path,
    )

    model_path = OUTPUT_DIR / "benchmark_tabular_dl_residual_mlp.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "category_maps": category_maps,
            "numeric_means": numeric_means.tolist(),
            "numeric_stds": numeric_stds.tolist(),
            "model_info": model_info,
            "training_summary": training_summary,
        },
        model_path,
    )

    metrics_path = OUTPUT_DIR / "metrics_dl.json"
    summary = {
        "dataset": {
            "rows": int(len(dataset)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_sample_rows": int(len(train_sample)),
            "validation_rows": int(len(valid_df)),
            "test_sample_rows": int(len(test_sample)),
            "runtime_counts": {key: int(value) for key, value in dataset["runtime"].value_counts().to_dict().items()},
            "latency_summary_ms": summarize_latency(dataset["latency_ms"].to_numpy()),
        },
        "model": {
            **model_info,
            "why_it_fits": (
                "An embedding-based tabular neural network is suitable for mixed categorical/numeric trace data. "
                "Entity embeddings learn dense representations for runtime, region, and function groups, while the "
                "MLP models non-linear interactions with memory and temporal features."
            ),
            "features": CATEGORICAL_COLUMNS + NUMERIC_COLUMNS,
            "hyperparameters": {
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "hidden_dims": list(HIDDEN_DIMS),
                "dropout": DROPOUT,
                "patience": PATIENCE,
            },
            "training_summary": {
                **training_summary,
                "test_loss": test_loss,
            },
            "regression_summary": regression_summary,
        },
        "optimization": {
            "technique": "Deep learning prediction-guided selective prewarming",
            "assumption": (
                "The top-k predicted slow cold starts are prewarmed and their cold start latency "
                "is reduced to the 1st-percentile warm floor estimated from the training data."
            ),
            "warm_floor_ms": warm_floor_ms,
            "selected_budget_fraction": SELECTED_BUDGET,
            "random_policy": [metrics_to_dict(item) for item in random_results],
            "dl_guided_policy": [metrics_to_dict(item) for item in model_results],
            "oracle_upper_bound": [metrics_to_dict(item) for item in oracle_results],
        },
        "artifacts": {
            "plot": str(plot_path.resolve()),
            "metrics": str(metrics_path.resolve()),
            "model": str(model_path.resolve()),
        },
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Deep learning analysis complete.")
    print(f"Plot: {summary['artifacts']['plot']}")
    print(f"Metrics: {summary['artifacts']['metrics']}")
    print(f"Saved model: {summary['artifacts']['model']}")
    print("Training backend:", json.dumps(model_info, indent=2))
    print("Model metrics:", json.dumps(regression_summary, indent=2))
    print(
        "Selected budget result:",
        json.dumps(
            {
                "budget_percent": SELECTED_BUDGET * 100,
                "baseline_mean_ms": selected_metrics.baseline_mean_ms,
                "optimized_mean_ms": selected_metrics.optimized_mean_ms,
                "baseline_p95_ms": selected_metrics.baseline_p95_ms,
                "optimized_p95_ms": selected_metrics.optimized_p95_ms,
                "total_saved_ms": selected_metrics.total_saved_ms,
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
