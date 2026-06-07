from __future__ import annotations

import importlib
import json
import os
import subprocess
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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
OUTPUT_DIR = Path(os.getenv("BENCHMARK_OUTPUT_DIR", "/kaggle/working/benchmark_results_ml_random_forest"))
RANDOM_SEED = 42
TRAIN_FRACTION = 0.80
TRAIN_SAMPLE_SIZE = int(os.getenv("BENCHMARK_TRAIN_SAMPLE_SIZE", "250000"))
TEST_SAMPLE_SIZE = int(os.getenv("BENCHMARK_TEST_SAMPLE_SIZE", "150000"))
TOP_FUNCTIONS = 100
VISUALIZATION_SAMPLE = 20_000
SELECTED_BUDGET = 0.10
BUDGETS = [0.00, 0.01, 0.02, 0.05, 0.10, 0.20]
MODEL_BACKEND = os.getenv("BENCHMARK_MODEL_BACKEND", "random_forest").lower()
ACCELERATOR = os.getenv("BENCHMARK_ACCELERATOR", "auto").lower()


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
        if runtime_col is None:
            out["runtime"] = "benchmark-runtime"
        else:
            out["runtime"] = frame[runtime_col].astype(str).replace("", "unknown").fillna("unknown")
        if memory_col is None:
            out["memoryMB"] = 128
        else:
            out["memoryMB"] = pd.to_numeric(frame[memory_col], errors="coerce").fillna(128).clip(lower=64)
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


def build_preprocessor(use_sparse: bool) -> ColumnTransformer:
    categorical_columns = ["runtime", "region", "function_bucket"]
    numeric_columns = [
        "memoryMB",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "log_function_frequency",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=use_sparse),
                categorical_columns,
            ),
            ("numeric", "passthrough", numeric_columns),
        ],
        sparse_threshold=1.0 if use_sparse else 0.0,
    )

    return preprocessor


def cuda_is_visible() -> bool:
    visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")
    return visible_devices not in (None, "", "-1")


def probe_cuda_runtime() -> bool:
    if cuda_is_visible():
        return True

    try:
        torch = importlib.import_module("torch")
        if bool(torch.cuda.is_available()):
            return True
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0 and "GPU " in result.stdout
    except Exception:
        return False


def should_try_cuda() -> bool:
    if ACCELERATOR in {"cpu", "none"}:
        return False
    if ACCELERATOR in {"gpu", "cuda"}:
        return True
    return probe_cuda_runtime()


def build_xgboost_estimator() -> tuple[object | None, dict[str, str] | None]:
    if MODEL_BACKEND in {"sklearn", "histgb", "random_forest", "extra_trees"}:
        return None, None

    try:
        xgb = importlib.import_module("xgboost")
    except ModuleNotFoundError:
        return None, None

    xgb_version = getattr(xgb, "__version__", "unknown")
    major_version_text = xgb_version.split(".", 1)[0]
    major_version = int(major_version_text) if major_version_text.isdigit() else 0

    xgb_params: dict[str, object] = {
        "objective": "reg:squarederror",
        "n_estimators": 450,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 8,
        "reg_alpha": 0.01,
        "reg_lambda": 1.0,
        "random_state": RANDOM_SEED,
        "n_jobs": 2,
        "eval_metric": "rmse",
    }

    accelerator_name = "cpu"
    if should_try_cuda():
        accelerator_name = "cuda"
        if major_version >= 2:
            xgb_params.update(
                {
                    "tree_method": "hist",
                    "device": "cuda",
                }
            )
        else:
            xgb_params.update(
                {
                    "tree_method": "gpu_hist",
                    "predictor": "gpu_predictor",
                }
            )
    else:
        xgb_params["tree_method"] = "hist"

    estimator = xgb.XGBRegressor(**xgb_params)
    info = {
        "algorithm": "XGBRegressor on log(latency_ms)",
        "backend": "xgboost",
        "accelerator": accelerator_name,
        "library_version": xgb_version,
    }
    return estimator, info


def build_model() -> tuple[Pipeline, dict[str, str]]:
    xgb_estimator, xgb_info = build_xgboost_estimator()
    if xgb_estimator is not None and xgb_info is not None:
        preprocessor = build_preprocessor(use_sparse=True)
        return (
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", xgb_estimator),
                ]
            ),
            xgb_info,
        )

    if MODEL_BACKEND == "random_forest":
        model = RandomForestRegressor(
            n_estimators=320,
            max_depth=24,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=RANDOM_SEED,
        )
        info = {
            "algorithm": "RandomForestRegressor on log(latency_ms)",
            "backend": "random_forest",
            "accelerator": "cpu",
            "library_version": "scikit-learn",
        }
    elif MODEL_BACKEND == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=420,
            max_depth=26,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=RANDOM_SEED,
        )
        info = {
            "algorithm": "ExtraTreesRegressor on log(latency_ms)",
            "backend": "extra_trees",
            "accelerator": "cpu",
            "library_version": "scikit-learn",
        }
    else:
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.08,
            max_iter=250,
            max_depth=8,
            min_samples_leaf=50,
            l2_regularization=0.05,
            random_state=RANDOM_SEED,
        )
        info = {
            "algorithm": "HistGradientBoostingRegressor on log(latency_ms)",
            "backend": "histgb",
            "accelerator": "cpu",
            "library_version": "scikit-learn",
        }

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(use_sparse=False)),
            ("model", model),
        ]
    ), info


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
        signal = rng.random(len(actual_ms))
        runs.append(simulate_policy(actual_ms, signal, budget_fraction, floor_ms))

    optimized_means = np.array([run.optimized_mean_ms for run in runs], dtype="float64")
    optimized_p95s = np.array([run.optimized_p95_ms for run in runs], dtype="float64")
    saved = np.array([run.total_saved_ms for run in runs], dtype="float64")

    return OptimizationMetrics(
        budget_fraction=budget_fraction,
        baseline_mean_ms=runs[0].baseline_mean_ms,
        baseline_p95_ms=runs[0].baseline_p95_ms,
        optimized_mean_ms=float(np.mean(optimized_means)),
        optimized_p95_ms=float(np.mean(optimized_p95s)),
        total_saved_ms=float(np.mean(saved)),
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
    ax.set_title("Prediction Quality on Test Sample")

    ax = axes[0, 1]
    bins = np.logspace(np.log10(max(1.0, actual_viz.min())), np.log10(max(actual_viz.max(), 2.0)), 35)
    ax.hist(actual_viz, bins=bins, alpha=0.55, label="Original cold starts")
    ax.hist(optimized_viz, bins=bins, alpha=0.55, label=f"After ML prewarming ({int(SELECTED_BUDGET * 100)}%)")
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
    ax.plot(budget_pct, [result.optimized_mean_ms for result in model_results], marker="o", label="ML-guided prewarming")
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
    ax.plot(budget_pct, [result.optimized_p95_ms for result in model_results], marker="o", label="ML-guided prewarming")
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
            "Serverless Cold Start Benchmarks (Prediction-Guided Prewarming)\n"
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

    dataset = load_dataset(DATASET_PATH)

    split_index = int(len(dataset) * TRAIN_FRACTION)
    train_df = dataset.iloc[:split_index].copy()
    test_df = dataset.iloc[split_index:].copy()
    train_df, test_df = add_function_features(train_df, test_df)

    train_sample = sample_frame(train_df, TRAIN_SAMPLE_SIZE)
    test_sample = sample_frame(test_df, TEST_SAMPLE_SIZE)

    feature_columns = [
        "runtime",
        "region",
        "function_bucket",
        "memoryMB",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "log_function_frequency",
    ]

    x_train = train_sample[feature_columns]
    y_train_log = np.log1p(train_sample["latency_ms"].to_numpy())
    x_test = test_sample[feature_columns]
    y_test_ms = test_sample["latency_ms"].to_numpy()

    model, model_info = build_model()
    try:
        model.fit(x_train, y_train_log)
    except Exception as exc:
        if model_info["backend"] == "xgboost" and model_info["accelerator"] == "cuda":
            print(f"CUDA training failed, falling back to CPU. Reason: {exc}")
            cpu_previous = os.environ.get("BENCHMARK_ACCELERATOR")
            os.environ["BENCHMARK_ACCELERATOR"] = "cpu"
            try:
                model, model_info = build_model()
                model.fit(x_train, y_train_log)
            finally:
                if cpu_previous is None:
                    os.environ.pop("BENCHMARK_ACCELERATOR", None)
                else:
                    os.environ["BENCHMARK_ACCELERATOR"] = cpu_previous
        else:
            raise

    predicted_test_ms = np.maximum(np.expm1(model.predict(x_test)), 1.0)

    baseline_predictor = np.full_like(y_test_ms, fill_value=float(np.median(train_sample["latency_ms"])))

    regression_summary = {
        model_info["backend"]: regression_metrics(y_test_ms, predicted_test_ms),
        "median_baseline": regression_metrics(y_test_ms, baseline_predictor),
    }

    warm_floor_ms = float(np.percentile(train_sample["latency_ms"], 1))

    random_results: list[OptimizationMetrics] = []
    model_results: list[OptimizationMetrics] = []
    oracle_results: list[OptimizationMetrics] = []

    for budget in BUDGETS:
        random_results.append(average_random_policy(y_test_ms, budget, warm_floor_ms))
        model_results.append(simulate_policy(y_test_ms, predicted_test_ms, budget, warm_floor_ms))
        oracle_results.append(simulate_policy(y_test_ms, y_test_ms, budget, warm_floor_ms))

    selected_metrics = next(
        result for result in model_results if abs(result.budget_fraction - SELECTED_BUDGET) < 1e-12
    )

    create_visualizations(
        actual_ms=y_test_ms,
        predicted_ms=predicted_test_ms,
        floor_ms=warm_floor_ms,
        selected_budget_metrics=selected_metrics,
        random_results=random_results,
        model_results=model_results,
        oracle_results=oracle_results,
        output_path=OUTPUT_DIR / "optimization_summary.png",
    )

    summary = {
        "dataset": {
            "rows": int(len(dataset)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_sample_rows": int(len(train_sample)),
            "test_sample_rows": int(len(test_sample)),
            "runtime_counts": {key: int(value) for key, value in dataset["runtime"].value_counts().to_dict().items()},
            "latency_summary_ms": summarize_latency(dataset["latency_ms"].to_numpy()),
        },
        "model": {
            "algorithm": model_info["algorithm"],
            "backend": model_info["backend"],
            "accelerator": model_info["accelerator"],
            "library_version": model_info["library_version"],
            "why_it_fits": (
                "This trace is a large tabular dataset with non-linear relationships, "
                "mixed categorical/numeric features, and a heavily skewed regression target."
            ),
            "features": feature_columns,
            "regression_summary": regression_summary,
        },
        "optimization": {
            "technique": "Prediction-guided selective prewarming",
            "assumption": (
                "The top-k predicted slow cold starts are prewarmed and their cold start latency "
                "is reduced to the 1st-percentile warm floor estimated from the training data."
            ),
            "warm_floor_ms": warm_floor_ms,
            "selected_budget_fraction": SELECTED_BUDGET,
            "random_policy": [metrics_to_dict(item) for item in random_results],
            "ml_guided_policy": [metrics_to_dict(item) for item in model_results],
            "oracle_upper_bound": [metrics_to_dict(item) for item in oracle_results],
        },
        "artifacts": {
            "plot": str((OUTPUT_DIR / "optimization_summary.png").resolve()),
            "metrics": str((OUTPUT_DIR / "metrics.json").resolve()),
        },
    }

    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Analysis complete.")
    print(f"Plot: {summary['artifacts']['plot']}")
    print(f"Metrics: {summary['artifacts']['metrics']}")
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
