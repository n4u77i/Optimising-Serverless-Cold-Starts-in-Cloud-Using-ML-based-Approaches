from __future__ import annotations

import importlib
import json
import os
import random
import tarfile
import zipfile
from collections import deque
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BENCHMARK_WORKSPACE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().resolve()
DEFAULT_DATASET_PATH = Path("/kaggle/input/datasets/hamzakhan1990/serverless-coldstart-benchmarks-v2/dataset")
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
OUTPUT_DIR = Path(os.getenv("BENCHMARK_RL_OUTPUT_DIR", "/kaggle/working/benchmark_results_rl_dueling_dqn"))
RANDOM_SEED = int(os.getenv("BENCHMARK_RL_RANDOM_SEED", "42"))
TRAIN_FRACTION = 0.80
TRAIN_SAMPLE_SIZE = int(os.getenv("BENCHMARK_RL_TRAIN_SAMPLE_SIZE", "220000"))
TEST_SAMPLE_SIZE = int(os.getenv("BENCHMARK_RL_TEST_SAMPLE_SIZE", "120000"))
SELECTED_BUDGET = float(os.getenv("BENCHMARK_RL_BUDGET", "0.10"))
EPISODE_LENGTH = int(os.getenv("BENCHMARK_RL_EPISODE_LENGTH", "512"))
TRAIN_EPISODES = int(os.getenv("BENCHMARK_RL_TRAIN_EPISODES", "320"))
BATCH_SIZE = int(os.getenv("BENCHMARK_RL_BATCH_SIZE", "512"))
REPLAY_CAPACITY = int(os.getenv("BENCHMARK_RL_REPLAY_CAPACITY", "50000"))
LEARNING_RATE = float(os.getenv("BENCHMARK_RL_LEARNING_RATE", "0.0008"))
GAMMA = float(os.getenv("BENCHMARK_RL_GAMMA", "0.98"))
TARGET_UPDATE_INTERVAL = int(os.getenv("BENCHMARK_RL_TARGET_UPDATE_INTERVAL", "15"))
GRADIENT_STEPS_PER_EPISODE = int(
    os.getenv("BENCHMARK_RL_GRADIENT_STEPS_PER_EPISODE", "24")
)
WARMUP_TRANSITIONS = int(os.getenv("BENCHMARK_RL_WARMUP_TRANSITIONS", "4000"))
EPSILON_START = float(os.getenv("BENCHMARK_RL_EPSILON_START", "1.0"))
EPSILON_END = float(os.getenv("BENCHMARK_RL_EPSILON_END", "0.05"))
EPSILON_DECAY_EPISODES = int(os.getenv("BENCHMARK_RL_EPSILON_DECAY_EPISODES", "220"))
HIDDEN_DIMS = tuple(
    int(x)
    for x in os.getenv("BENCHMARK_RL_HIDDEN_DIMS", "256,128,64").split(",")
    if x
)
DROPOUT = float(os.getenv("BENCHMARK_RL_DROPOUT", "0.10"))
RL_AGENT = os.getenv("BENCHMARK_RL_AGENT", "dueling_dqn").lower()
TOP_FUNCTIONS = int(os.getenv("BENCHMARK_RL_TOP_FUNCTIONS", "100"))
VALID_FRACTION = float(os.getenv("BENCHMARK_RL_VALID_FRACTION", "0.10"))
VISUALIZATION_SAMPLE = 20000

CATEGORICAL_COLUMNS = ["runtime", "region", "function_bucket"]
NUMERIC_COLUMNS = [
    "memoryMB",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "log_function_frequency",
]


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


def split_train_valid(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_count = max(1, int(len(frame) * VALID_FRACTION))
    shuffled = frame.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    valid_df = shuffled.iloc[:valid_count].copy()
    train_df = shuffled.iloc[valid_count:].copy()
    return train_df, valid_df


def regression_metrics(actual_ms: np.ndarray, predicted_ms: np.ndarray) -> dict[str, float]:
    residual = actual_ms - predicted_ms
    abs_residual = np.abs(residual)
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((actual_ms - np.mean(actual_ms)) ** 2))
    return {
        "mae_ms": float(np.mean(abs_residual)),
        "rmse_ms": float(np.sqrt(np.mean(residual ** 2))),
        "r2": float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0,
        "mape_percent": float(np.mean(abs_residual / np.maximum(actual_ms, 1.0)) * 100.0),
    }


def summarize_latency(values_ms: np.ndarray) -> dict[str, float]:
    return {
        "mean_ms": float(np.mean(values_ms)),
        "median_ms": float(np.median(values_ms)),
        "p95_ms": float(np.percentile(values_ms, 95)),
        "p99_ms": float(np.percentile(values_ms, 99)),
    }


def build_category_maps(train_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for column in CATEGORICAL_COLUMNS:
        values = sorted(train_df[column].astype(str).unique().tolist())
        mapping = {"__unknown__": 0}
        mapping.update({value: idx + 1 for idx, value in enumerate(values)})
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


def load_torch_modules():
    try:
        torch = importlib.import_module("torch")
        nn = importlib.import_module("torch.nn")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyTorch is required for the RL script. Kaggle usually includes it.") from exc
    return torch, nn


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.buffer = deque(maxlen=capacity)

    def push(self, item) -> None:
        self.buffer.append(item)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return tuple(np.stack(items) if i in {0, 1, 4, 5} else np.array(items) for i, items in enumerate(zip(*batch)))

    def __len__(self) -> int:
        return len(self.buffer)


def set_seeds() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch, _ = load_torch_modules()
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def build_q_network(category_maps: dict[str, dict[str, int]], numeric_dim: int):
    torch, nn = load_torch_modules()
    specs = []
    for column in CATEGORICAL_COLUMNS:
        card = len(category_maps[column])
        emb_dim = min(32, max(4, round(1.6 * (card ** 0.25))))
        specs.append((card, emb_dim))

    class DQN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(card, dim) for card, dim in specs])
            inp = sum(dim for _, dim in specs) + numeric_dim
            layers = []
            cur = inp
            for hidden in HIDDEN_DIMS:
                layers += [nn.Linear(cur, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(DROPOUT)]
                cur = hidden
            layers.append(nn.Linear(cur, 2))
            self.net = nn.Sequential(*layers)

        def forward(self, x_cat, x_num):
            emb = [layer(x_cat[:, i]) for i, layer in enumerate(self.embeddings)]
            return self.net(torch.cat(emb + [x_num], dim=1))

    class DuelingDQN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(card, dim) for card, dim in specs])
            inp = sum(dim for _, dim in specs) + numeric_dim
            trunk_layers = []
            cur = inp
            for hidden in HIDDEN_DIMS:
                trunk_layers += [nn.Linear(cur, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(DROPOUT)]
                cur = hidden
            self.trunk = nn.Sequential(*trunk_layers)
            self.value_head = nn.Linear(cur, 1)
            self.adv_head = nn.Linear(cur, 2)

        def forward(self, x_cat, x_num):
            emb = [layer(x_cat[:, i]) for i, layer in enumerate(self.embeddings)]
            features = torch.cat(emb + [x_num], dim=1)
            latent = self.trunk(features)
            value = self.value_head(latent)
            advantage = self.adv_head(latent)
            return value + (advantage - advantage.mean(dim=1, keepdim=True))

    if RL_AGENT in {"dqn", "double_dqn"}:
        model = DQN().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        algo_name = "Budget-Aware Deep Q-Network (DQN)" if RL_AGENT == "dqn" else "Budget-Aware Double DQN"
    elif RL_AGENT in {"dueling_dqn", "dueling"}:
        model = DuelingDQN().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        algo_name = "Budget-Aware Dueling DQN"
    else:
        raise ValueError("Unsupported BENCHMARK_RL_AGENT value. Supported: dqn, double_dqn, dueling_dqn.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    info = {
        "algorithm": algo_name,
        "agent": RL_AGENT,
        "backend": "pytorch",
        "accelerator": str(device),
        "hidden_dims": list(HIDDEN_DIMS),
        "dropout": DROPOUT,
    }
    return model, device, info


def make_state(cat_row: np.ndarray, num_row: np.ndarray, budget_ratio: float, progress_ratio: float):
    dyn = np.array([budget_ratio, progress_ratio], dtype="float32")
    return cat_row.astype("int64"), np.concatenate([num_row.astype("float32"), dyn], dtype="float32")


def epsilon_for_episode(ep: int) -> float:
    if ep >= EPSILON_DECAY_EPISODES:
        return EPSILON_END
    ratio = ep / max(1, EPSILON_DECAY_EPISODES)
    return EPSILON_START + (EPSILON_END - EPSILON_START) * ratio


def optimize(policy_net, target_net, replay, optimizer, device):
    if len(replay) < max(BATCH_SIZE, WARMUP_TRANSITIONS):
        return None
    torch, _ = load_torch_modules()
    loss_fn = torch.nn.SmoothL1Loss()
    losses = []
    for _ in range(GRADIENT_STEPS_PER_EPISODE):
        s_cat, s_num, acts, rews, n_cat, n_num, dones = replay.sample(BATCH_SIZE)
        s_cat = torch.tensor(s_cat, dtype=torch.long, device=device)
        s_num = torch.tensor(s_num, dtype=torch.float32, device=device)
        acts = torch.tensor(acts, dtype=torch.long, device=device)
        rews = torch.tensor(rews, dtype=torch.float32, device=device)
        n_cat = torch.tensor(n_cat, dtype=torch.long, device=device)
        n_num = torch.tensor(n_num, dtype=torch.float32, device=device)
        dones = torch.tensor(dones, dtype=torch.float32, device=device)
        q = policy_net(s_cat, s_num).gather(1, acts.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if RL_AGENT == "double_dqn":
                next_actions = policy_net(n_cat, n_num).argmax(dim=1, keepdim=True)
                next_q = target_net(n_cat, n_num).gather(1, next_actions).squeeze(1)
            else:
                next_q = target_net(n_cat, n_num).max(dim=1).values
            target = rews + GAMMA * next_q * (1.0 - dones)
        loss = loss_fn(q, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def train_policy(policy_net, target_net, device, train_cat, train_num, train_latency, warm_floor_ms: float):
    torch, _ = load_torch_modules()
    optimizer = torch.optim.AdamW(policy_net.parameters(), lr=LEARNING_RATE)
    replay = ReplayBuffer(REPLAY_CAPACITY)
    reward_scale = max(1.0, float(np.percentile(train_latency, 95) - warm_floor_ms))
    episode_budget = max(1, int(EPISODE_LENGTH * SELECTED_BUDGET))
    max_start = max(0, len(train_latency) - EPISODE_LENGTH - 1)
    history = []

    if len(train_latency) < 2:
        raise ValueError("Training split is too small for RL. Increase TRAIN_SAMPLE_SIZE or use a larger dataset slice.")

    for ep in range(1, TRAIN_EPISODES + 1):
        start = random.randint(0, max_start) if max_start > 0 else 0
        episode_len = min(EPISODE_LENGTH, len(train_latency) - start)
        if episode_len <= 0:
            continue
        budget_cap = min(episode_budget, episode_len)
        budget = budget_cap
        eps = epsilon_for_episode(ep - 1)
        total_reward = 0.0
        total_saved = 0.0
        for step in range(episode_len):
            idx = start + step
            state = make_state(
                train_cat[idx],
                train_num[idx],
                budget / max(1, budget_cap),
                step / max(1, episode_len - 1),
            )
            if random.random() < eps:
                chosen = random.randint(0, 1)
            else:
                with torch.no_grad():
                    q = policy_net(
                        torch.tensor(state[0][None, :], dtype=torch.long, device=device),
                        torch.tensor(state[1][None, :], dtype=torch.float32, device=device),
                    )
                    chosen = int(torch.argmax(q, dim=1).item())
            execute = 1 if chosen == 1 and budget > 0 else 0
            saved = float(train_latency[idx] - warm_floor_ms) if execute else 0.0
            reward = (saved / reward_scale) + (-0.02 if chosen == 1 and budget <= 0 else 0.0)
            if execute:
                budget -= 1
            done = 1.0 if step == episode_len - 1 else 0.0
            if done:
                next_state = (np.zeros_like(state[0]), np.zeros_like(state[1]))
            else:
                nidx = idx + 1
                next_state = make_state(
                    train_cat[nidx],
                    train_num[nidx],
                    budget / max(1, budget_cap),
                    (step + 1) / max(1, episode_len - 1),
                )
            replay.push((state[0], state[1], execute, reward, next_state[0], next_state[1], done))
            total_reward += reward
            total_saved += saved
        loss = optimize(policy_net, target_net, replay, optimizer, device)
        if ep % TARGET_UPDATE_INTERVAL == 0:
            target_net.load_state_dict(policy_net.state_dict())
        history.append({"episode": ep, "epsilon": eps, "reward": total_reward, "saved_ms": total_saved, "loss": loss})
        print(
            f"Episode {ep:03d}/{TRAIN_EPISODES} | epsilon={eps:.3f} | reward={total_reward:.3f} | "
            f"saved_ms={total_saved:.1f} | loss={'n/a' if loss is None else f'{loss:.5f}'} | device={device}"
        )
    target_net.load_state_dict(policy_net.state_dict())
    return history, episode_budget


def run_rl_policy(policy_net, device, cat_arr, num_arr, latency_ms, warm_floor_ms: float, episode_budget: int):
    torch, _ = load_torch_modules()
    optimized = latency_ms.copy().astype("float32")
    actions = np.zeros(len(latency_ms), dtype="int64")
    scores = np.zeros(len(latency_ms), dtype="float32")
    with torch.no_grad():
        for start in range(0, len(latency_ms), EPISODE_LENGTH):
            end = min(start + EPISODE_LENGTH, len(latency_ms))
            segment_len = end - start
            budget_cap = min(episode_budget, segment_len)
            budget = budget_cap
            for local, idx in enumerate(range(start, end)):
                state = make_state(
                    cat_arr[idx],
                    num_arr[idx],
                    budget / max(1, budget_cap),
                    local / max(1, segment_len - 1),
                )
                q = policy_net(
                    torch.tensor(state[0][None, :], dtype=torch.long, device=device),
                    torch.tensor(state[1][None, :], dtype=torch.float32, device=device),
                )
                q_np = q.squeeze(0).cpu().numpy()
                scores[idx] = float(q_np[1] - q_np[0])
                action = 1 if int(np.argmax(q_np)) == 1 and budget > 0 else 0
                actions[idx] = action
                if action:
                    optimized[idx] = warm_floor_ms
                    budget -= 1
    return optimized, actions, scores


def summarize_policy(actual_ms: np.ndarray, optimized_ms: np.ndarray, actions: np.ndarray) -> dict[str, float]:
    return {
        "mean_ms": float(np.mean(optimized_ms)),
        "p95_ms": float(np.percentile(optimized_ms, 95)),
        "total_saved_ms": float(np.sum(actual_ms - optimized_ms)),
        "prewarm_fraction": float(np.mean(actions)),
    }


def random_policy(actual_ms: np.ndarray, warm_floor_ms: float, episode_budget: int, repeats: int = 8) -> dict[str, float]:
    rng = np.random.default_rng(RANDOM_SEED)
    runs = []
    for _ in range(repeats):
        optimized = actual_ms.copy().astype("float32")
        actions = np.zeros(len(actual_ms), dtype="int64")
        for start in range(0, len(actual_ms), EPISODE_LENGTH):
            end = min(start + EPISODE_LENGTH, len(actual_ms))
            budget = min(episode_budget, end - start)
            idxs = np.arange(start, end)
            chosen = rng.choice(idxs, size=budget, replace=False)
            optimized[chosen] = warm_floor_ms
            actions[chosen] = 1
        runs.append(summarize_policy(actual_ms, optimized, actions))
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def oracle_policy(actual_ms: np.ndarray, warm_floor_ms: float, episode_budget: int) -> dict[str, float]:
    optimized = actual_ms.copy().astype("float32")
    actions = np.zeros(len(actual_ms), dtype="int64")
    for start in range(0, len(actual_ms), EPISODE_LENGTH):
        end = min(start + EPISODE_LENGTH, len(actual_ms))
        budget = min(episode_budget, end - start)
        local = actual_ms[start:end]
        chosen = np.argpartition(local, -budget)[-budget:] + start
        optimized[chosen] = warm_floor_ms
        actions[chosen] = 1
    return summarize_policy(actual_ms, optimized, actions)


def create_plot(actual_ms, optimized_rl, history, random_metrics, rl_metrics, oracle_metrics, out_path: Path) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(len(actual_ms), size=min(VISUALIZATION_SAMPLE, len(actual_ms)), replace=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot([h["episode"] for h in history], [h["reward"] for h in history], label="Reward")
    losses = [np.nan if h["loss"] is None else h["loss"] for h in history]
    axes[0, 0].plot([h["episode"] for h in history], losses, label="Loss")
    axes[0, 0].set_title("RL Training")
    axes[0, 0].legend()
    bins = np.logspace(np.log10(max(1.0, actual_ms[idx].min())), np.log10(max(actual_ms[idx].max(), 2.0)), 35)
    axes[0, 1].hist(actual_ms[idx], bins=bins, alpha=0.55, label="Original")
    axes[0, 1].hist(optimized_rl[idx], bins=bins, alpha=0.55, label="After RL")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_title("Latency Distribution Shift")
    axes[0, 1].legend()
    labels = ["Baseline", "Random", "RL", "Oracle"]
    mean_vals = [float(np.mean(actual_ms)), random_metrics["mean_ms"], rl_metrics["mean_ms"], oracle_metrics["mean_ms"]]
    p95_vals = [float(np.percentile(actual_ms, 95)), random_metrics["p95_ms"], rl_metrics["p95_ms"], oracle_metrics["p95_ms"]]
    axes[1, 0].bar(labels, mean_vals, color=["gray", "tab:blue", "tab:orange", "tab:green"])
    axes[1, 0].set_title("Mean Latency Comparison")
    axes[1, 1].bar(labels, p95_vals, color=["gray", "tab:blue", "tab:orange", "tab:green"])
    axes[1, 1].set_title("P95 Latency Comparison")
    fig.suptitle(
        f"Serverless Cold Start Benchmarks (RL {RL_AGENT.upper()}) | {int(SELECTED_BUDGET * 100)}% budget | "
        f"mean reduction={(1 - rl_metrics['mean_ms'] / np.mean(actual_ms)) * 100:.1f}% | "
        f"p95 reduction={(1 - rl_metrics['p95_ms'] / np.percentile(actual_ms, 95)) * 100:.1f}%"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seeds()
    dataset = load_dataset(DATASET_PATH)
    split_idx = int(len(dataset) * TRAIN_FRACTION)
    train_df, test_df = dataset.iloc[:split_idx].copy(), dataset.iloc[split_idx:].copy()
    train_df, test_df = add_function_features(train_df, test_df)
    train_sample, test_sample = sample_frame(train_df, TRAIN_SAMPLE_SIZE), sample_frame(test_df, TEST_SAMPLE_SIZE)
    train_fit, valid_df = split_train_valid(train_sample)
    cat_maps = build_category_maps(train_fit)
    means, stds = fit_numeric_scaler(train_fit)
    train_cat, valid_cat, test_cat = (apply_category_maps(df, cat_maps) for df in (train_fit, valid_df, test_sample))
    train_num, valid_num, test_num = (transform_numeric(df, means, stds) for df in (train_fit, valid_df, test_sample))
    train_latency = train_fit["latency_ms"].to_numpy(dtype="float32")
    valid_latency = valid_df["latency_ms"].to_numpy(dtype="float32")
    test_latency = test_sample["latency_ms"].to_numpy(dtype="float32")
    warm_floor_ms = float(np.percentile(train_fit["latency_ms"], 1))
    policy_net, device, model_info = build_q_network(cat_maps, len(NUMERIC_COLUMNS) + 2)
    target_net, _, _ = build_q_network(cat_maps, len(NUMERIC_COLUMNS) + 2)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()
    print(
        f"Training {model_info['algorithm']} on {model_info['accelerator']} | "
        f"train_rows={len(train_fit)} | valid_rows={len(valid_df)} | test_rows={len(test_sample)}"
    )
    history, episode_budget = train_policy(policy_net, target_net, device, train_cat, train_num, train_latency, warm_floor_ms)
    optimized_rl, rl_actions, rl_scores = run_rl_policy(policy_net, device, test_cat, test_num, test_latency, warm_floor_ms, episode_budget)
    rl_metrics = summarize_policy(test_latency, optimized_rl, rl_actions)
    random_metrics = random_policy(test_latency, warm_floor_ms, episode_budget)
    oracle_metrics = oracle_policy(test_latency, warm_floor_ms, episode_budget)
    score_surrogate = np.maximum(rl_scores - rl_scores.min() + 1.0, 1.0)
    regression_summary = {
        "rl_q_score_surrogate": regression_metrics(test_latency, score_surrogate),
        "median_baseline": regression_metrics(test_latency, np.full_like(test_latency, np.median(train_latency))),
    }
    plot_path = OUTPUT_DIR / "optimization_summary_rl.png"
    create_plot(test_latency, optimized_rl, history, random_metrics, rl_metrics, oracle_metrics, plot_path)
    torch, _ = load_torch_modules()
    model_path = OUTPUT_DIR / "benchmark_rl_dueling_dqn.pt"
    torch.save(
        {
            "model_state_dict": policy_net.state_dict(),
            "category_maps": cat_maps,
            "numeric_means": means.tolist(),
            "numeric_stds": stds.tolist(),
            "model_info": model_info,
            "episode_budget": episode_budget,
            "history": history,
        },
        model_path,
    )
    metrics_path = OUTPUT_DIR / "metrics_rl.json"
    summary = {
        "dataset": {
            "rows": int(len(dataset)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_sample_rows": int(len(train_sample)),
            "validation_rows": int(len(valid_df)),
            "test_sample_rows": int(len(test_sample)),
            "latency_summary_ms": summarize_latency(dataset["latency_ms"].to_numpy()),
        },
        "model": {
            **model_info,
            "why_it_fits": (
                "A budget-aware DQN treats prewarming as a sequential decision problem and learns when to spend "
                "limited prewarming slots based on context plus remaining budget."
            ),
            "features": CATEGORICAL_COLUMNS + NUMERIC_COLUMNS + ["budget_remaining_ratio", "progress_ratio"],
            "hyperparameters": {
                "train_episodes": TRAIN_EPISODES,
                "episode_length": EPISODE_LENGTH,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "gamma": GAMMA,
            },
            "regression_surrogate_summary": regression_summary,
        },
        "optimization": {
            "technique": "RL-guided sequential selective prewarming",
            "assumption": "Each episode has a fixed prewarming budget and prewarmed events drop to the training warm floor.",
            "warm_floor_ms": warm_floor_ms,
            "selected_budget_fraction": SELECTED_BUDGET,
            "episode_budget": episode_budget,
            "baseline": {"mean_ms": float(np.mean(test_latency)), "p95_ms": float(np.percentile(test_latency, 95))},
            "random_policy": random_metrics,
            "rl_policy": rl_metrics,
            "oracle_policy": oracle_metrics,
        },
        "artifacts": {
            "plot": str(plot_path.resolve()),
            "metrics": str(metrics_path.resolve()),
            "model": str(model_path.resolve()),
        },
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Reinforcement learning analysis complete.")
    print(f"Plot: {summary['artifacts']['plot']}")
    print(f"Metrics: {summary['artifacts']['metrics']}")
    print(f"Saved model: {summary['artifacts']['model']}")
    print("Training backend:", json.dumps(model_info, indent=2))
    print(
        "Selected budget result:",
        json.dumps(
            {
                "budget_percent": SELECTED_BUDGET * 100,
                "baseline_mean_ms": summary["optimization"]["baseline"]["mean_ms"],
                "optimized_mean_ms": rl_metrics["mean_ms"],
                "baseline_p95_ms": summary["optimization"]["baseline"]["p95_ms"],
                "optimized_p95_ms": rl_metrics["p95_ms"],
                "total_saved_ms": rl_metrics["total_saved_ms"],
                "random_mean_ms": random_metrics["mean_ms"],
                "oracle_mean_ms": oracle_metrics["mean_ms"],
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
