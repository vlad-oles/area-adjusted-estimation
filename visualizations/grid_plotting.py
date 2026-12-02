"""Helpers for grids of mapped rare-class proportion r and omission ratio q.

All configuration fields and displayed labels use r=N1/N and q=p2*N2/N1.
Legacy archives and caches use the opposite symbols. They are resolved at the
storage boundary, without renaming old results or rerunning simulations.
"""

from pathlib import Path
from datetime import datetime
import io
import json
import lzma
import operator
import re
import tarfile
import time
import warnings

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm


RATIO_COL = "sampling_ratio"
AREA_COL = "N_dot1"
REPLICATION_RE = re.compile(r"replication_(\d+)\.csv$")
CYAN = "#00eeee"
RED = "#ff0000"
DARK = "#07051b"
GREY = "#808080"
DASHED_REFERENCE_STYLE = {
    "linewidth": 1.2,
    "linestyle": (0, (2, 2)),
}
RELATIVE_ERROR_BAND_LEVELS = np.asarray(
    [*np.linspace(0.0, 0.9, 10), 0.95, 1.0], dtype=np.float64
)
RELATIVE_ERROR_QUANTILE_LEVELS = RELATIVE_ERROR_BAND_LEVELS[1:]
CACHE_VERSION = 2
PUBLISHED_SUMMARY_VERSION = 1
PAPER_DPI = 300


class _ForwardOnlyReader(io.RawIOBase):
    """Adapt a tar stream member to the interface pandas expects."""

    def __init__(self, source):
        super().__init__()
        self._source = source

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, buffer):
        data = self._source.read(len(buffer))
        size = len(data)
        buffer[:size] = data
        return size

    def close(self):
        try:
            self._source.close()
        finally:
            super().close()


def report_progress(message):
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


def _percent_label(value):
    return f"{100 * float(value):g}%"


def _is_original_map_value(value, original_value):
    return (
        original_value is not None
        and np.isclose(value, original_value, rtol=0, atol=1e-12)
    )


def _facet_parameter_label(name, value, original_value):
    label = f"{name}={100 * float(value):g}\\%"
    if _is_original_map_value(value, original_value):
        return rf"$\mathbf{{{label}}}$"
    return f"${label}$"


def _bold_original_tick(ticks, original_value):
    if original_value is None:
        return
    target = _percent_label(original_value)
    for tick in ticks:
        if tick.get_text() == target:
            tick.set_fontweight("bold")


def _original_map_values(configurations):
    return (
        configurations.attrs.get("original_r"),
        configurations.attrs.get("original_q"),
    )


def build_configurations(root_dir, data_dir=None):
    """Reconstruct the grid exactly as simulations/simulate.py does."""
    root_dir = Path(root_dir)
    if data_dir is None:
        grid_dir = root_dir / "grid"
        data_dirs = [grid_dir, root_dir] if grid_dir.is_dir() else [root_dir]
    else:
        data_dirs = [Path(data_dir)]

    def source_directory(dirname):
        candidates = [directory / dirname for directory in data_dirs]
        return next(
            (path for path in candidates
             if path.is_dir() or _resolve_archive_path(
                 Path(f"{path}.tar.gz")
             ).is_file()),
            candidates[0],
        )

    params = json.loads((root_dir / "map_params.json").read_text())
    grid = json.loads((root_dir / "map_params_grid.json").read_text())

    eps = params["eps"]
    alpha = params["alpha"]
    p1 = params["p1"]
    base_n1 = params["N1dot"] * params["px_per_km2"]
    base_n2 = params["N2dot"] * params["px_per_km2"]
    total = round(base_n1 + base_n2)
    z = float(norm.ppf(1 - alpha / 2))
    sd1 = np.sqrt(p1 * (1 - p1))

    records = []
    for r in grid["r"]:
        n1 = round(r * total)
        n2 = total - n1
        n_ap = a_priori_sample_size_bound(r, eps, alpha)
        for q in grid["q"]:
            p2 = q * n1 / n2
            if not 0 < p2 < 1:
                raise ValueError(
                    "Invalid grid cell "
                    f"r={_percent_label(r)}, "
                    f"q={_percent_label(q)}: p2={p2}"
                )
            sd2 = np.sqrt(p2 * (1 - p2))
            true_area = n1 * (1 - p1) + n2 * p2
            n_min = int(
                np.ceil(
                    (z / eps * (n1 * sd1 + n2 * sd2) / true_area) ** 2
                )
            )
            lambda_opt = n1 * sd1 / (n2 * sd2)
            stem = (
                f"eps={eps},alpha={alpha},p1={p1:.4f},p2={p2:.4f},"
                f"N1={n1:.0f},N2={n2:.0f}"
            )
            sim_dir = source_directory(f"{stem},q={q!r},r={r!r}")
            legacy_sim_dir = source_directory(f"{stem},q={r!r},r={q!r}")
            records.append(
                {
                    "r": float(r),
                    "q": float(q),
                    "eps": eps,
                    "alpha": alpha,
                    "p1": p1,
                    "p2": p2,
                    "N1": n1,
                    "N2": n2,
                    "true_area": true_area,
                    "n_min": n_min,
                    "n_ap": n_ap,
                    "lambda_opt": lambda_opt,
                    "sim_dir": sim_dir,
                    "archive_path": _resolve_archive_path(
                        Path(f"{sim_dir}.tar.gz")
                    ),
                    "legacy_sim_dir": legacy_sim_dir,
                    "legacy_archive_path": _resolve_archive_path(
                        Path(f"{legacy_sim_dir}.tar.gz")
                    ),
                }
            )

    configurations = pd.DataFrame.from_records(records)
    configurations.attrs["original_r"] = base_n1 / (base_n1 + base_n2)
    configurations.attrs["original_q"] = params["p2"] * base_n2 / base_n1
    expected = len(grid["r"]) * len(grid["q"])
    if len(configurations) != expected:
        raise AssertionError(
            f"Expected {expected} grid cells, got {len(configurations)}"
        )
    return params, grid, configurations


def _replication_number(path):
    match = REPLICATION_RE.fullmatch(Path(path).name)
    if match is None:
        raise ValueError(f"Unexpected replication filename: {path}")
    return int(match.group(1))


def _float_bits(value):
    return np.float64(value).view(np.int64).item()


def _directory_fingerprint(files, config):
    if not files:
        return np.asarray(
            [CACHE_VERSION, 0, 0, 0, 0, _float_bits(config.true_area)],
            dtype=np.int64,
        )
    stats = [path.stat() for path in files]
    return np.asarray(
        [
            CACHE_VERSION,
            0,
            len(files),
            sum(stat.st_size for stat in stats),
            max(stat.st_mtime_ns for stat in stats),
            _float_bits(config.true_area),
        ],
        dtype=np.int64,
    )


def _archive_fingerprint(archive_path, config):
    stat = Path(archive_path).stat()
    return np.asarray(
        [
            CACHE_VERSION,
            1,
            1,
            stat.st_size,
            stat.st_mtime_ns,
            _float_bits(config.true_area),
        ],
        dtype=np.int64,
    )


def _resolve_archive_path(archive_path):
    """Prefer a completed XZ archive, including for old gzip configurations."""
    archive_path = Path(archive_path)
    for suffix in (".tar.xz", ".tar.gz"):
        if archive_path.name.endswith(suffix):
            stem = str(archive_path)[:-len(suffix)]
            for extension in (".tar.xz", ".tar.gz"):
                candidate = Path(f"{stem}{extension}")
                if candidate.is_file():
                    return candidate
            break
    return archive_path


def _archive_path(config):
    configured = getattr(config, "archive_path", None)
    if configured is not None:
        return _resolve_archive_path(configured)
    return _resolve_archive_path(Path(f"{config.sim_dir}.tar.gz"))


def _choose_source(config, source_mode):
    if source_mode not in {"auto", "archive", "directory"}:
        raise ValueError(
            "source_mode must be 'auto', 'archive', or 'directory'"
        )

    current = [("archive", _archive_path(config)), ("directory", Path(config.sim_dir))]
    legacy_archive = getattr(config, "legacy_archive_path", None)
    legacy_directory = getattr(config, "legacy_sim_dir", None)
    legacy = []
    if legacy_archive is not None:
        legacy.append(("archive", _resolve_archive_path(legacy_archive)))
    if legacy_directory is not None:
        legacy.append(("directory", Path(legacy_directory)))
    for kind, path in current + legacy:
        if source_mode != "auto" and source_mode != kind:
            continue
        if path.is_file() if kind == "archive" else path.is_dir():
            return kind, path
    return current[0] if source_mode == "archive" else current[1]


def _empty_result(config, source_count=0, skipped=0):
    return {
        "r": float(config.r),
        "q": float(config.q),
        "replications": np.asarray([], dtype=np.int32),
        "n": np.asarray([], dtype=np.int32),
        "ratio": np.asarray([], dtype=float),
        "terminal_relative_error": np.asarray([], dtype=float),
        "q95_relative_error": np.asarray([], dtype=float),
        "relative_error_quantile_levels": (
            RELATIVE_ERROR_QUANTILE_LEVELS.copy()
        ),
        "relative_error_quantiles": np.empty(
            (len(RELATIVE_ERROR_QUANTILE_LEVELS), 0), dtype=np.float32
        ),
        "source_count": int(source_count),
        "skipped": int(skipped),
        "cache_hit": False,
    }


def _cache_path(cache_dir, config, max_replications, max_steps):
    replication_tag = "all" if max_replications is None else str(max_replications)
    steps_tag = "all" if max_steps is None else str(max_steps)
    filename = (
        f"q={config.q!r},r={config.r!r},"
        f"replications={replication_tag},steps={steps_tag}.npz"
    )
    # Separate the new notation from old keys, which may denote another cell.
    return Path(cache_dir) / "r_mapped" / filename


def _legacy_cache_path(cache_dir, config, max_replications, max_steps):
    replication_tag = "all" if max_replications is None else str(max_replications)
    steps_tag = "all" if max_steps is None else str(max_steps)
    return Path(cache_dir) / (
        f"q={config.r!r},r={config.q!r},"
        f"replications={replication_tag},steps={steps_tag}.npz"
    )


def _read_replication_csv(source):
    return pd.read_csv(
        source,
        usecols=[RATIO_COL, AREA_COL],
        dtype={RATIO_COL: "float64", AREA_COL: "float64"},
    )


def _summarize_replication(frame, config, max_steps_before_stop):
    if frame.empty:
        raise ValueError("empty CSV")

    ratio = float(frame[RATIO_COL].iloc[-1])
    if not np.isfinite(ratio):
        raise ValueError("non-finite terminal sampling ratio")

    areas = frame[AREA_COL].to_numpy()
    finite_indices = np.flatnonzero(np.isfinite(areas))
    if finite_indices.size == 0:
        raise ValueError("no finite area estimates")
    first_finite = int(finite_indices[0])
    if not np.all(np.isfinite(areas[first_finite:])):
        raise ValueError("non-finite area after the initial estimate")

    relative_error = (
        np.abs(areas[first_finite:] - config.true_area)
        / config.true_area
    )
    if max_steps_before_stop is not None:
        relative_error = relative_error[-max_steps_before_stop:]
    relative_error = relative_error[::-1].astype(np.float32)
    return len(frame), ratio, float(relative_error[0]), relative_error


def load_configuration(
    config,
    cache_dir,
    *,
    source_mode="auto",
    max_replications=None,
    max_steps_before_stop=None,
    trajectory_chunk_size=256,
    refresh_cache=False,
    progress_callback=None,
    progress_interval=None,
):
    """Stream one grid cell and retain terminal values and percentile curves."""
    if max_replications is not None:
        try:
            max_replications = operator.index(max_replications)
        except TypeError as error:
            raise TypeError(
                "max_replications must be an integer or None"
            ) from error
        if max_replications < 0:
            raise ValueError("max_replications must be nonnegative or None")
    if max_steps_before_stop is not None:
        try:
            max_steps_before_stop = operator.index(max_steps_before_stop)
        except TypeError as error:
            raise TypeError(
                "max_steps_before_stop must be an integer or None"
            ) from error
        if max_steps_before_stop <= 0:
            raise ValueError(
                "max_steps_before_stop must be positive or None"
            )
    try:
        trajectory_chunk_size = operator.index(trajectory_chunk_size)
    except TypeError as error:
        raise TypeError("trajectory_chunk_size must be an integer") from error
    if trajectory_chunk_size <= 0:
        raise ValueError("trajectory_chunk_size must be positive")
    if progress_interval is not None:
        try:
            progress_interval = operator.index(progress_interval)
        except TypeError as error:
            raise TypeError("progress_interval must be an integer") from error
        if progress_interval <= 0:
            raise ValueError("progress_interval must be positive")

    source_kind, source_path = _choose_source(config, source_mode)
    files = None
    if source_kind == "archive":
        if source_path.is_file():
            fingerprint = _archive_fingerprint(source_path, config)
        else:
            fingerprint = np.asarray(
                [
                    CACHE_VERSION,
                    1,
                    0,
                    0,
                    0,
                    _float_bits(config.true_area),
                ],
                dtype=np.int64,
            )
    else:
        files = list(source_path.glob("replication_*.csv"))
        if not files and source_path.is_dir():
            files = list(source_path.glob("*/replication_*.csv"))
        files.sort(key=_replication_number)
        if max_replications is not None:
            files = files[:max_replications]
        fingerprint = _directory_fingerprint(files, config)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(
        cache_dir, config, max_replications, max_steps_before_stop
    )
    cache_candidates = [
        cache_path,
        _legacy_cache_path(cache_dir, config, max_replications, max_steps_before_stop),
    ]
    for candidate in cache_candidates:
        if refresh_cache or not candidate.is_file():
            continue
        try:
            with np.load(candidate, allow_pickle=False) as cached:
                if np.array_equal(cached["fingerprint"], fingerprint):
                    quantile_levels = cached[
                        "relative_error_quantile_levels"
                    ]
                    quantile_curves = cached["relative_error_quantiles"]
                    if not np.array_equal(
                        quantile_levels,
                        RELATIVE_ERROR_QUANTILE_LEVELS,
                    ):
                        raise ValueError("unexpected cached quantile levels")
                    if (
                        quantile_curves.ndim != 2
                        or quantile_curves.shape[0]
                        != len(RELATIVE_ERROR_QUANTILE_LEVELS)
                    ):
                        raise ValueError("unexpected cached quantile shape")
                    q95_index = int(
                        np.flatnonzero(
                            np.isclose(
                                RELATIVE_ERROR_QUANTILE_LEVELS, 0.95
                            )
                        )[0]
                    )
                    return {
                        "r": float(config.r),
                        "q": float(config.q),
                        "replications": cached["replications"],
                        "n": cached["n"],
                        "ratio": cached["ratio"],
                        "terminal_relative_error": cached[
                            "terminal_relative_error"
                        ],
                        "q95_relative_error": quantile_curves[
                            q95_index
                        ].copy(),
                        "relative_error_quantile_levels": quantile_levels,
                        "relative_error_quantiles": quantile_curves,
                        "source_count": int(cached["source_count"]),
                        "skipped": int(cached["skipped"]),
                        "cache_hit": True,
                    }
        except (OSError, KeyError, ValueError):
            warnings.warn(f"Ignoring unreadable cache: {candidate}")

    if source_kind == "archive" and not source_path.is_file():
        warnings.warn(f"Missing simulation archive: {source_path}")
        return _empty_result(config)
    if source_kind == "directory" and not files:
        return _empty_result(config)

    replications = []
    sample_sizes = []
    ratios = []
    terminal_errors = []
    reversed_relative_errors = []
    skipped = 0
    source_count = 0
    processed_count = 0
    source_complete = True

    def report_source_progress(count):
        if (
            progress_callback is not None
            and progress_interval is not None
            and count % progress_interval == 0
        ):
            progress_callback(count)

    def consume(replication, source):
        frame = _read_replication_csv(source)
        n, ratio, terminal_error, relative_error = _summarize_replication(
            frame, config, max_steps_before_stop
        )
        replications.append(replication)
        sample_sizes.append(n)
        ratios.append(ratio)
        terminal_errors.append(terminal_error)
        reversed_relative_errors.append(relative_error)

    if source_kind == "directory":
        source_count = len(files)
        for path in files:
            try:
                before = path.stat()
                consume(_replication_number(path), path)
                after = path.stat()
                if (
                    before.st_size != after.st_size
                    or before.st_mtime_ns != after.st_mtime_ns
                ):
                    raise RuntimeError("file changed while it was being read")
            except (
                OSError,
                RuntimeError,
                UnicodeError,
                ValueError,
                pd.errors.ParserError,
            ):
                skipped += 1
            processed_count += 1
            report_source_progress(processed_count)
    else:
        archive_before = _archive_fingerprint(source_path, config)
        try:
            with tarfile.open(source_path, mode="r|*") as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    try:
                        replication = _replication_number(member.name)
                    except ValueError:
                        continue
                    if (
                        max_replications is not None
                        and source_count >= max_replications
                    ):
                        break
                    source_count += 1
                    try:
                        extracted = archive.extractfile(member)
                        if extracted is None:
                            raise OSError("could not read archive member")
                        raw = _ForwardOnlyReader(extracted)
                        with io.BufferedReader(
                            raw, buffer_size=1024 * 1024
                        ) as buffered:
                            consume(replication, buffered)
                    except (
                        OSError,
                        UnicodeError,
                        ValueError,
                        pd.errors.ParserError,
                    ):
                        skipped += 1
                    report_source_progress(source_count)
            if not np.array_equal(
                archive_before, _archive_fingerprint(source_path, config)
            ):
                raise RuntimeError("archive changed while it was being read")
        except (
            EOFError, OSError, RuntimeError, tarfile.TarError, lzma.LZMAError
        ) as error:
            source_complete = False
            warnings.warn(f"Stopped reading {source_path}: {error}")

    if not reversed_relative_errors:
        warnings.warn(
            f"r={_percent_label(config.r)}, "
            f"q={_percent_label(config.q)}: "
            "no valid replication files"
        )
        return _empty_result(config, source_count, skipped)

    history = min(len(values) for values in reversed_relative_errors)
    quantile_curves = np.empty(
        (len(RELATIVE_ERROR_QUANTILE_LEVELS), history),
        dtype=np.float32,
    )
    for lo in range(0, history, trajectory_chunk_size):
        hi = min(history, lo + trajectory_chunk_size)
        block = np.stack(
            [values[lo:hi] for values in reversed_relative_errors]
        )
        quantile_curves[:, lo:hi] = np.quantile(
            block,
            RELATIVE_ERROR_QUANTILE_LEVELS,
            axis=0,
            overwrite_input=True,
        )
    q95_index = int(
        np.flatnonzero(
            np.isclose(RELATIVE_ERROR_QUANTILE_LEVELS, 0.95)
        )[0]
    )
    q95 = quantile_curves[q95_index].copy()

    result = {
        "r": float(config.r),
        "q": float(config.q),
        "replications": np.asarray(replications, dtype=np.int32),
        "n": np.asarray(sample_sizes, dtype=np.int32),
        "ratio": np.asarray(ratios, dtype=float),
        "terminal_relative_error": np.asarray(terminal_errors, dtype=float),
        "q95_relative_error": q95,
        "relative_error_quantile_levels": (
            RELATIVE_ERROR_QUANTILE_LEVELS.copy()
        ),
        "relative_error_quantiles": quantile_curves,
        "source_count": source_count,
        "skipped": skipped,
        "cache_hit": False,
    }
    if source_complete:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            fingerprint=fingerprint,
            replications=result["replications"],
            n=result["n"],
            ratio=result["ratio"],
            terminal_relative_error=result["terminal_relative_error"],
            q95_relative_error=result["q95_relative_error"],
            relative_error_quantile_levels=result[
                "relative_error_quantile_levels"
            ],
            relative_error_quantiles=result["relative_error_quantiles"],
            source_count=np.asarray(result["source_count"]),
            skipped=np.asarray(result["skipped"]),
        )
    if skipped:
        warnings.warn(
            f"r={_percent_label(config.r)}, "
            f"q={_percent_label(config.q)}: skipped "
            f"{skipped} of {source_count} files"
        )
    return result


def load_grid_results(
    configurations,
    cache_dir,
    *,
    source_mode="auto",
    max_replications=None,
    max_steps_before_stop=None,
    trajectory_chunk_size=256,
    refresh_cache=False,
    show_progress=False,
):
    results = {}
    total = len(configurations)
    if max_replications is None:
        progress_interval = 1000
        progress_total = None
    else:
        try:
            progress_total = operator.index(max_replications)
        except TypeError:
            progress_total = None
        progress_interval = (
            max(1, progress_total // 10)
            if progress_total is not None and progress_total > 0
            else 1
        )
    for position, config in enumerate(
        configurations.itertuples(index=False), start=1
    ):
        key = (float(config.r), float(config.q))
        if show_progress:
            report_progress(
                f"Grid load: starting configuration {position}/{total} "
                f"(r={_percent_label(config.r)}, "
                f"q={_percent_label(config.q)})"
            )
        started = time.perf_counter()
        progress_callback = None
        if show_progress:
            def progress_callback(count):
                if progress_total is None:
                    amount = f"{count:,}"
                else:
                    amount = f"{count:,}/{progress_total:,}"
                report_progress(
                    f"Grid load: configuration {position}/{total} "
                    f"(r={_percent_label(config.r)}, "
                    f"q={_percent_label(config.q)}): "
                    f"read {amount} replication files"
                )
        result = load_configuration(
            config,
            cache_dir,
            source_mode=source_mode,
            max_replications=max_replications,
            max_steps_before_stop=max_steps_before_stop,
            trajectory_chunk_size=trajectory_chunk_size,
            refresh_cache=refresh_cache,
            progress_callback=progress_callback,
            progress_interval=progress_interval,
        )
        results[key] = result
        if show_progress:
            elapsed = time.perf_counter() - started
            source = "cache hit" if result["cache_hit"] else "processed"
            report_progress(
                f"Grid load: completed configuration {position}/{total} "
                f"(r={_percent_label(config.r)}, "
                f"q={_percent_label(config.q)}): "
                f"{len(result['n']):,} valid, "
                f"{result['skipped']:,} skipped; "
                f"{source} in {elapsed:.1f} s"
            )
    return results


def set_paper_style():
    """Apply the shared styling used by the paper's plotting notebooks."""
    sns.set_context(
        "paper", rc={"axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11}
    )
    sns.set_style("darkgrid")


def paper_output_dir(repository_dir, kind="figures"):
    """Return the shared directory for paper figures or numeric tables."""
    if kind not in {"figures", "tables"}:
        raise ValueError("kind must be 'figures' or 'tables'")
    directory = Path(repository_dir) / "outputs" / kind
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_published_grid_results(
    configurations,
    summary_dir,
    *,
    expected_replications=10000,
    show_progress=False,
):
    """Read complete, versioned summaries without accessing raw simulations.

    These are published inputs, rather than disposable archive caches. Each NPZ
    carries the physical configuration, target accuracy and confidence level,
    terminal arrays, and the full common history of percentile curves. Missing
    or incompatible inputs raise an error; this function never rebuilds them.
    """
    if isinstance(expected_replications, (bool, np.bool_)):
        raise TypeError("expected_replications must be a positive integer")
    try:
        expected_replications = operator.index(expected_replications)
    except TypeError as error:
        raise TypeError(
            "expected_replications must be a positive integer"
        ) from error
    if expected_replications <= 0:
        raise ValueError("expected_replications must be a positive integer")

    metadata = ("r", "q", "p1", "p2", "N1", "N2", "true_area", "eps", "alpha")
    array_keys = (
        "replications", "n", "ratio", "terminal_relative_error",
        "q95_relative_error", "relative_error_quantile_levels",
        "relative_error_quantiles", "source_count", "skipped",
    )
    required = {"summary_version", *metadata, *array_keys}
    results = {}
    for position, config in enumerate(configurations.itertuples(index=False), 1):
        path = Path(summary_dir) / (
            f"q={config.q!r},r={config.r!r},replications=all,steps=all.npz"
        )
        try:
            with np.load(path, allow_pickle=False) as published:
                missing = required.difference(published.files)
                if missing:
                    raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
                values = {key: published[key] for key in required}
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Missing published summary: {path}") from error
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid published summary {path}: {error}") from error

        def fail(message):
            raise ValueError(f"Invalid published summary {path}: {message}")

        def scalar(name, *, integer=False):
            value = values[name]
            if value.ndim != 0 or value.dtype.kind not in "iuf":
                fail(f"{name} must be a numeric scalar")
            if not np.isfinite(value):
                fail(f"{name} must be finite")
            if integer and not np.issubdtype(value.dtype, np.integer):
                fail(f"{name} must be an integer")
            return value.item()

        if scalar("summary_version", integer=True) != PUBLISHED_SUMMARY_VERSION:
            fail(f"unsupported summary_version (expected {PUBLISHED_SUMMARY_VERSION})")
        for name in metadata:
            value = scalar(name, integer=name in ("N1", "N2"))
            expected = getattr(config, name)
            if not np.isclose(value, expected, rtol=1e-12, atol=0):
                fail(f"{name} does not match the requested configuration")
        if scalar("source_count", integer=True) != expected_replications:
            fail(f"source_count must equal {expected_replications}")
        if scalar("skipped", integer=True) != 0:
            fail("complete published summaries cannot contain skipped runs")

        for name in ("replications", "n", "ratio", "terminal_relative_error"):
            value = values[name]
            if value.shape != (expected_replications,):
                fail(f"{name} must contain {expected_replications} values")
            if value.dtype.kind not in "iuf" or not np.all(np.isfinite(value)):
                fail(f"{name} must contain finite numeric values")
        replications = values["replications"]
        if (
            not np.issubdtype(replications.dtype, np.integer)
            or np.any(replications < 0)
            or len(np.unique(replications)) != expected_replications
        ):
            fail("replications must contain unique nonnegative integer IDs")
        sample_sizes = values["n"]
        if not np.issubdtype(sample_sizes.dtype, np.integer) or np.any(sample_sizes < 2):
            fail("n must contain integer sample sizes of at least 2")
        if np.any(values["ratio"] <= 0):
            fail("ratio must contain positive values")
        if np.any(values["terminal_relative_error"] < 0):
            fail("terminal_relative_error cannot be negative")

        levels = values["relative_error_quantile_levels"]
        if not np.array_equal(levels, RELATIVE_ERROR_QUANTILE_LEVELS):
            fail("unexpected percentile levels")
        curves = values["relative_error_quantiles"]
        history = int(np.min(sample_sizes)) - 1
        if curves.shape != (len(levels), history):
            fail("percentile curves must retain the full common history")
        if (
            curves.dtype.kind not in "iuf"
            or not np.all(np.isfinite(curves))
            or np.any(curves < 0)
            or np.any(np.diff(curves, axis=0) < 0)
        ):
            fail("percentile curves must be finite, nonnegative and ordered")
        q95_index = int(np.flatnonzero(np.isclose(levels, 0.95))[0])
        if not np.array_equal(values["q95_relative_error"], curves[q95_index]):
            fail("q95_relative_error does not match its percentile curve")
        if not np.allclose(
            curves[:, 0],
            np.quantile(values["terminal_relative_error"], levels),
            rtol=1e-6,
            atol=1e-7,
        ):
            fail("stopping percentiles do not match terminal relative errors")

        key = (float(config.r), float(config.q))
        if key in results:
            fail("duplicate configuration")
        results[key] = {
            "r": key[0],
            "q": key[1],
            **{name: values[name] for name in array_keys},
            "source_count": int(values["source_count"]),
            "skipped": 0,
            "cache_hit": True,
            "source": "published_summary",
        }
        if show_progress:
            report_progress(
                f"Published summaries: {position}/{len(configurations)} "
                f"(r={_percent_label(config.r)}, q={_percent_label(config.q)}): "
                f"{expected_replications:,} valid simulations"
            )
    return results


def load_paper_grid(repository_dir, *, show_progress=False):
    """Load the paper's configurations and published summaries from a checkout."""
    repository_dir = Path(repository_dir)
    params, grid, configurations = build_configurations(repository_dir / "simulations")
    results = load_published_grid_results(
        configurations,
        repository_dir / "data" / "published_summaries",
        show_progress=show_progress,
    )
    return params, grid, configurations, results


def completeness_table(configurations, results, expected_replications=10000):
    rows = []
    for config in configurations.itertuples(index=False):
        result = results[(float(config.r), float(config.q))]
        valid = len(result["n"])
        rows.append(
            {
                "r": config.r,
                "q": config.q,
                "valid_replications": valid,
                "source_files": result["source_count"],
                "skipped_files": result["skipped"],
                "completion": valid / expected_replications,
            }
        )
    return pd.DataFrame(rows)


def summary_table(configurations, results):
    rows = []
    for config in configurations.itertuples(index=False):
        result = results[(float(config.r), float(config.q))]
        if len(result["n"]) == 0:
            q95_stopping_relative_error = np.nan
            median_n_over_min = np.nan
            median_ratio_over_opt = np.nan
        else:
            q95_stopping_relative_error = np.quantile(
                result["terminal_relative_error"], 0.95
            )
            median_n_over_min = np.median(result["n"]) / config.n_min
            median_ratio_over_opt = (
                np.median(result["ratio"]) / config.lambda_opt
            )
        rows.append(
            {
                "r": config.r,
                "q": config.q,
                "q95_stopping_relative_error": (
                    q95_stopping_relative_error
                ),
                "median_n_over_n_min": median_n_over_min,
                "median_ratio_over_lambda_opt": median_ratio_over_opt,
                "replications": len(result["n"]),
            }
        )
    return pd.DataFrame(rows)


def _grid_values(configurations):
    r_values = configurations["r"].drop_duplicates().tolist()
    q_values = configurations["q"].drop_duplicates().tolist()
    return r_values, q_values


def a_priori_sample_size_bound(r, eps, alpha, p1_upper=0.5):
    """Return the rounded worst-case normal-approximation benchmark."""
    r = float(r)
    p1_upper = float(p1_upper)
    if not 0 < r < 1:
        raise ValueError("r must be between 0 and 1")
    if not 0 < p1_upper < 1:
        raise ValueError("p1_upper must be between 0 and 1")
    if eps <= 0 or not 0 < alpha < 1:
        raise ValueError(
            "eps must be positive and alpha must be between 0 and 1"
        )

    # N1dot/N2dot = r/(1-r), so this is the ODS value 2*N1dot/N2dot.
    p2_upper = 2 * r / (1 - r)
    p2_star = min(
        p2_upper,
        r * (1 - p1_upper) / (1 + r + 2 * np.sqrt(r * p1_upper)),
    )
    z = float(norm.ppf(1 - alpha / 2))
    numerator = (
        r * np.sqrt(p1_upper * (1 - p1_upper))
        + (1 - r) * np.sqrt(p2_star * (1 - p2_star))
    )
    denominator = r * (1 - p1_upper) + (1 - r) * p2_star
    return int(np.ceil((z / eps * numerator / denominator) ** 2))


def supplementary_summary_table(
    configurations,
    results,
    params,
    stopping_tolerance=0.1,
):
    """Numeric q-by-r summaries shared by supplementary tables and plots."""
    threshold = float(np.float32(stopping_tolerance))
    rows = []
    for config in configurations.itertuples(index=False):
        result = results[(float(config.r), float(config.q))]
        errors = np.asarray(result["terminal_relative_error"], dtype=float)
        sample_sizes = np.asarray(result["n"], dtype=float)
        ratios = np.asarray(result["ratio"], dtype=float)
        n_min = int(np.ceil(config.n_min))

        q95 = (
            float(np.quantile(errors, 0.95))
            if errors.size
            else np.nan
        )
        count_within = int(np.count_nonzero(errors <= threshold))
        percent_within = (
            100 * count_within / errors.size
            if errors.size
            else np.nan
        )
        median_n = (
            float(np.median(sample_sizes))
            if sample_sizes.size
            else np.nan
        )
        median_ratio = (
            float(np.median(ratios))
            if ratios.size
            else np.nan
        )
        rows.append(
            {
                "r": float(config.r),
                "q": float(config.q),
                "q95_stopping_relative_error": q95,
                "count_within_stopping_tolerance": count_within,
                "stopping_error_replications": errors.size,
                "percent_within_stopping_tolerance": percent_within,
                "n_min": n_min,
                "median_n": median_n,
                "median_n_over_n_min": median_n / n_min,
                "lambda_opt": float(config.lambda_opt),
                "median_allocation_ratio": median_ratio,
                "median_allocation_over_lambda_opt": (
                    median_ratio / config.lambda_opt
                ),
                "replications": sample_sizes.size,
            }
        )
    return pd.DataFrame(rows)



def text_grid_tables(
    configurations,
    results,
    params,
    stopping_tolerance=0.1,
):
    """Return copyable q-row by r-column text summaries for Plots 3--5."""
    rows = []
    for config in configurations.itertuples(index=False):
        result = results[(float(config.r), float(config.q))]
        errors = np.asarray(result["terminal_relative_error"], dtype=float)
        sample_sizes = np.asarray(result["n"], dtype=float)
        ratios = np.asarray(result["ratio"], dtype=float)
        n_min = int(np.ceil(config.n_min))
        n_min_text = f"{n_min:,}"

        if errors.size:
            q95 = float(np.quantile(errors, 0.95))
            threshold = float(np.float32(stopping_tolerance))
            count_within = int(np.count_nonzero(errors <= threshold))
            within = 100 * count_within / errors.size
            error_cell = (
                f"{q95:.4f} | {count_within:,}/{errors.size:,} | {within:.1f}%"
            )
        else:
            error_cell = "NA | 0/0 | NA"

        if sample_sizes.size:
            median_n = float(np.median(sample_sizes))
            median_n_text = f"{median_n:,.1f}".rstrip("0").rstrip(".")
            sample_cell = (
                f"{n_min_text} | {median_n_text} | {median_n / n_min:.3f}"
            )
        else:
            sample_cell = f"{n_min_text} | NA | NA"

        if ratios.size:
            median_ratio = float(np.median(ratios))
            allocation_cell = (
                f"{config.lambda_opt:.4f} | {median_ratio:.4f} | "
                f"{median_ratio / config.lambda_opt:.3f}"
            )
        else:
            allocation_cell = f"{config.lambda_opt:.4f} | NA | NA"

        rows.append(
            {
                "r": float(config.r),
                "q": float(config.q),
                "relative_error": error_cell,
                "sample_size": sample_cell,
                "allocation": allocation_cell,
            }
        )

    summaries = pd.DataFrame(rows)
    r_values, q_values = _grid_values(configurations)

    def as_grid(column):
        table = summaries.pivot(index="q", columns="r", values=column)
        table = table.reindex(index=q_values, columns=r_values)
        table.index = [f"q={_percent_label(value)}" for value in q_values]
        table.columns = [f"r={_percent_label(value)}" for value in r_values]
        return table.rename_axis(index=None, columns=None)

    return {
        "relative_error": as_grid("relative_error"),
        "sample_size": as_grid("sample_size"),
        "allocation": as_grid("allocation"),
    }


def _config(configurations, r, q):
    selected = configurations[
        (configurations["r"] == r) & (configurations["q"] == q)
    ]
    if len(selected) != 1:
        raise KeyError(
            "Expected one configuration for "
            f"r={_percent_label(r)}, q={_percent_label(q)}"
        )
    return next(selected.itertuples(index=False))


def _formatted_median_n(values):
    median = float(np.median(values))
    return f"{median:,.1f}".rstrip("0").rstrip(".")


def _replications_per_panel_note(counts):
    counts = np.asarray(counts, dtype=int)
    if counts.size == 0:
        return "No replications"
    minimum = int(counts.min())
    maximum = int(counts.max())
    if minimum == maximum:
        noun = "replication" if minimum == 1 else "replications"
        return f"{minimum:,} {noun} per panel"
    return f"{minimum:,}–{maximum:,} replications per panel"


def _mark_panel(
    ax,
    r,
    q,
    row,
    col,
    count,
    y_label,
    *,
    show_count=True,
    original_r=None,
    original_q=None,
):
    if row == 0:
        ax.set_title(_facet_parameter_label("r", r, original_r))
    if col == 0:
        label = _facet_parameter_label("q", q, original_q)
        if y_label is not None:
            label += f"\n{y_label}"
        ax.set_ylabel(label)
    if show_count:
        ax.text(
            0.03,
            0.95,
            rf"$m={count:,}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
        )


def _report_panel_progress(
    plot_name,
    row,
    col,
    n_rows,
    n_cols,
    r,
    q,
    show_progress,
):
    if not show_progress:
        return
    completed = row * n_cols + col + 1
    total = n_rows * n_cols
    report_progress(
        f"{plot_name}: completed subplot {completed}/{total} "
        f"(r={_percent_label(r)}, q={_percent_label(q)})"
    )


def _save(fig, output_path, dpi):
    if output_path is not None:
        fig.savefig(output_path, bbox_inches="tight", dpi=dpi)


def _label_panel_grid(fig, axes, x_label, y_label, *, top):
    """Apply shared grid lines, typography, and axis labels to Figures 3–5."""
    label_size = plt.rcParams["axes.labelsize"]
    for row in axes:
        for col, ax in enumerate(row):
            ax.title.set_fontsize(label_size)
            ax.set_axisbelow("line")  # Above bands and bars, below reference lines.
            ax.grid(True)
            ax.set_xlabel("")
            if col != 0:
                ax.set_ylabel("")  # Clear the histogram's default count label.
    shared_x = fig.supxlabel(x_label, fontsize=label_size, y=0.01)
    shared_y = fig.supylabel(y_label, fontsize=label_size, x=0.008)
    fig.tight_layout(rect=(0, 0, 1, top))
    shared_x.set_x(
        (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    )
    shared_y.set_y(
        (axes[-1, 0].get_position().y0 + axes[0, 0].get_position().y1) / 2
    )


def _relative_error_band_style():
    midpoints = 0.5 * (
        RELATIVE_ERROR_BAND_LEVELS[:-1]
        + RELATIVE_ERROR_BAND_LEVELS[1:]
    )
    band_colors = plt.cm.inferno(midpoints[::-1])
    band_colors[-2] = to_rgba(DARK)
    band_colors[-1] = to_rgba(GREY)
    color_map = ListedColormap(band_colors)
    color_norm = BoundaryNorm(
        RELATIVE_ERROR_BAND_LEVELS,
        ncolors=len(band_colors),
    )
    return band_colors, color_map, color_norm


def plot_relative_error_grid(
    configurations,
    results,
    eps,
    *,
    output_path=None,
    dpi=300,
    y_max=0.5,
    max_iterations_before_stop=None,
    show_progress=False,
):
    """Plot 3: number each panel's aligned window from one through stopping."""
    if max_iterations_before_stop is not None:
        try:
            max_iterations_before_stop = operator.index(
                max_iterations_before_stop
            )
        except TypeError as error:
            raise TypeError(
                "max_iterations_before_stop must be an integer or None"
            ) from error
        if max_iterations_before_stop <= 0:
            raise ValueError(
                "max_iterations_before_stop must be positive or None"
            )

    r_values, q_values = _grid_values(configurations)
    original_r, original_q = _original_map_values(configurations)
    missing_bands = [
        (result.get("r"), result.get("q"))
        for result in results.values()
        if (
            "relative_error_quantile_levels" not in result
            or "relative_error_quantiles" not in result
        )
    ]
    if missing_bands:
        raise ValueError(
            "Plot 3 results do not contain percentile bands. Rerun "
            "load_grid_results with the updated grid_plotting module; "
            "older caches will be rebuilt once."
        )

    band_colors, band_color_map, band_color_norm = (
        _relative_error_band_style()
    )
    q95_linewidth = 2.0

    fig, axes = plt.subplots(
        len(q_values),
        len(r_values),
        figsize=(13, 14),
        sharex=False,
        sharey=True,
        squeeze=False,
    )
    for row, q in enumerate(q_values):
        for col, r in enumerate(r_values):
            ax = axes[row, col]
            result = results[(float(r), float(q))]
            curve = result["q95_relative_error"]
            quantile_levels = np.asarray(
                result["relative_error_quantile_levels"]
            )
            quantile_curves = np.asarray(
                result["relative_error_quantiles"]
            )
            if not np.array_equal(
                quantile_levels, RELATIVE_ERROR_QUANTILE_LEVELS
            ):
                raise ValueError(
                    f"r={_percent_label(r)}, "
                    f"q={_percent_label(q)}: "
                    "unexpected quantile levels"
                )
            if (
                quantile_curves.ndim != 2
                or quantile_curves.shape[0] != len(quantile_levels)
                or quantile_curves.shape[1]
                != len(result["q95_relative_error"])
            ):
                raise ValueError(
                    f"r={_percent_label(r)}, "
                    f"q={_percent_label(q)}: "
                    "unexpected quantile shape"
                )
            panel_history = min(
                len(curve),
                quantile_curves.shape[1],
            )
            if max_iterations_before_stop is not None:
                panel_history = min(
                    panel_history, max_iterations_before_stop
                )
            curve = curve[:panel_history]
            if curve.size:
                # The summaries store the stopping iteration first.
                x = np.arange(panel_history, 0, -1)
                for band, color in enumerate(band_colors):
                    lower = (
                        np.zeros(panel_history, dtype=np.float32)
                        if band == 0
                        else quantile_curves[band - 1, :panel_history]
                    )
                    upper = quantile_curves[band, :panel_history]
                    ax.fill_between(
                        x,
                        lower,
                        upper,
                        color=color,
                        linewidth=0,
                        zorder=1,
                    )
                # Keep the curve above the bands (1) and below the grid (1.5).
                ax.plot(x, curve, color=RED, lw=q95_linewidth, zorder=1.25)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
            ax.axhline(eps, color="white", zorder=5, **DASHED_REFERENCE_STYLE)
            ax.set_xlim(1, max(panel_history, 2))
            if panel_history > 1:
                # Show both window endpoints without crowding nearby ticks.
                span = panel_history - 1
                ticks = MaxNLocator(nbins=2, integer=True).tick_values(
                    1, panel_history
                )
                interior = ticks[
                    (ticks > 1 + 0.2 * span)
                    & (ticks < panel_history - 0.2 * span)
                ]
                if interior.size:
                    interior = interior[[
                        np.argmin(np.abs(interior - (panel_history + 1) / 2))
                    ]]
                ax.set_xticks(np.r_[1, interior, panel_history])
            else:
                ax.set_xticks([1] if panel_history else [])
            _mark_panel(
                ax,
                r,
                q,
                row,
                col,
                len(result["n"]),
                None,
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            _report_panel_progress(
                "Plot 3",
                row,
                col,
                len(q_values),
                len(r_values),
                r,
                q,
                show_progress,
            )

    axes[0, 0].set_ylim(0, y_max)
    _label_panel_grid(
        fig, axes, "Iteration within aligned window", "relative error", top=0.86
    )

    grid_left = axes[0, 0].get_position().x0
    grid_right = axes[0, -1].get_position().x1
    colorbar_axis = fig.add_axes(
        [grid_left, 0.885, grid_right - grid_left, 0.014]
    )
    colorbar_mappable = ScalarMappable(
        norm=band_color_norm,
        cmap=band_color_map,
    )
    colorbar_mappable.set_array([])
    colorbar = fig.colorbar(
        colorbar_mappable,
        cax=colorbar_axis,
        orientation="horizontal",
        spacing="proportional",
    )
    colorbar.set_ticks(RELATIVE_ERROR_BAND_LEVELS)
    colorbar.set_ticklabels(
        [
            "" if np.isclose(probability, 0.95)
            else f"{probability:.0%}"
            for probability in RELATIVE_ERROR_BAND_LEVELS
        ]
    )
    colorbar.ax.tick_params(length=0)
    plt.setp(colorbar.ax.spines.values(), visible=False)
    colorbar.ax.axvline(0.95, color=RED, lw=q95_linewidth)
    colorbar.ax.set_title(
        "relative error percentile", fontsize=plt.rcParams["axes.labelsize"], pad=4
    )
    tick_font = next(
        tick.get_fontproperties()
        for tick in colorbar.ax.get_xticklabels()
        if tick.get_text()
    )
    colorbar.ax.annotate(
        "95%",
        xy=(0.95, 1),
        xycoords=colorbar.ax.get_xaxis_transform(),
        xytext=(0, 2),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=RED,
        fontproperties=tick_font,
        annotation_clip=False,
    )

    _save(fig, output_path, dpi)
    return fig


def _panel_bins(values, reference, bins):
    """Use each panel's full data range, including its theoretical reference."""
    finite = np.append(np.asarray(values, dtype=float), float(reference))
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return bins
    lo, hi = finite.min(), finite.max()
    if lo == hi:
        width = abs(lo) * 0.05 or 0.5
        lo, hi = lo - width, hi + width
    return np.linspace(lo, hi, bins + 1)


def plot_sample_size_grid(
    configurations,
    results,
    *,
    output_path=None,
    dpi=300,
    bins=50,
    show_progress=False,
):
    """Plot 4: original raw-n count histograms in q-by-r facets."""
    r_values, q_values = _grid_values(configurations)
    original_r, original_q = _original_map_values(configurations)
    fig, axes = plt.subplots(
        len(q_values),
        len(r_values),
        figsize=(13, 14),
        sharex=False,
        sharey=True,
        squeeze=False,
    )
    for row, q in enumerate(q_values):
        for col, r in enumerate(r_values):
            ax = axes[row, col]
            config = _config(configurations, r, q)
            result = results[(float(r), float(q))]
            values = result["n"]
            if values.size:
                sns.histplot(
                    values,
                    bins=_panel_bins(values, config.n_min, bins),
                    kde=False,
                    lw=0.1,
                    color=CYAN,
                    alpha=0.5,
                    edgecolor="k",
                    ax=ax,
                )
                ax.axvline(np.median(values), color="k", zorder=5, **DASHED_REFERENCE_STYLE)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
            ax.axvline(config.n_min, color=RED, lw=1.2, zorder=4)
            ax.margins(x=0.03)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            _mark_panel(
                ax, r, q, row, col, len(values), None,
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            if row == 0 and hasattr(config, "n_ap"):
                n_ap_value = f"{int(config.n_ap):,}"
                n_ap_label = rf"$n_{{\mathrm{{AP}}}}={n_ap_value}$"
                if _is_original_map_value(r, original_r):
                    n_ap_label = rf"$\mathbf{{n_{{AP}}={n_ap_value}}}$"
                ax.set_title(ax.get_title() + "\n" + n_ap_label)
            _report_panel_progress(
                "Plot 4",
                row,
                col,
                len(q_values),
                len(r_values),
                r,
                q,
                show_progress,
            )

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                label=r"median $n$",
                color="k",
                **DASHED_REFERENCE_STYLE,
            ),
            Line2D([0], [0], color=RED, lw=1.2, label=r"$n_{\min}$"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
        fontsize=12,
    )
    _label_panel_grid(fig, axes, r"$n$", "# simulations", top=0.92)
    _save(fig, output_path, dpi)
    return fig


def plot_allocation_ratio_grid(
    configurations,
    results,
    *,
    output_path=None,
    dpi=300,
    bins=50,
    show_progress=False,
):
    """Plot 5: allocation lambda = n1/n2 count histograms in q-by-r facets."""
    r_values, q_values = _grid_values(configurations)
    original_r, original_q = _original_map_values(configurations)
    fig, axes = plt.subplots(
        len(q_values),
        len(r_values),
        figsize=(13, 14),
        sharex=False,
        sharey=True,
        squeeze=False,
    )
    for row, q in enumerate(q_values):
        for col, r in enumerate(r_values):
            ax = axes[row, col]
            config = _config(configurations, r, q)
            result = results[(float(r), float(q))]
            values = result["ratio"]
            if values.size:
                sns.histplot(
                    values,
                    bins=_panel_bins(values, config.lambda_opt, bins),
                    kde=False,
                    lw=0.1,
                    color=CYAN,
                    alpha=0.5,
                    edgecolor="k",
                    ax=ax,
                )
                ax.axvline(np.median(values), color="k", zorder=5, **DASHED_REFERENCE_STYLE)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
            ax.axvline(config.lambda_opt, color=RED, lw=1.2, zorder=4)
            ax.margins(x=0.03)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            _mark_panel(
                ax, r, q, row, col, len(values), None,
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            _report_panel_progress(
                "Plot 5",
                row,
                col,
                len(q_values),
                len(r_values),
                r,
                q,
                show_progress,
            )

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                label=r"median $\lambda$",
                color="k",
                **DASHED_REFERENCE_STYLE,
            ),
            Line2D(
                [0],
                [0],
                color=RED,
                lw=1.2,
                label=r"$\lambda_{\mathrm{opt}}$",
            ),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
        fontsize=12,
    )
    _label_panel_grid(fig, axes, r"$\lambda$", "# simulations", top=0.92)
    _save(fig, output_path, dpi)
    return fig


def plot_grid_overview(
    configurations,
    results,
    *,
    output_path=None,
    dpi=300,
    stopping_tolerance=None,
    show_progress=False,
):
    """All-at-once heatmaps summarizing Plots 3, 4, and 5."""
    summary = summary_table(configurations, results)
    r_values, q_values = _grid_values(configurations)
    original_r, original_q = _original_map_values(configurations)
    metrics = [
        (
            "q95_stopping_relative_error",
            "95th percentile stopping relative error",
            ".3f",
            "vlag" if stopping_tolerance is not None else "mako",
            stopping_tolerance,
        ),
        (
            "median_n_over_n_min",
            r"median $n/n_{\min}$",
            ".2f",
            "vlag",
            1,
        ),
        (
            "median_ratio_over_lambda_opt",
            r"median $(n_1:n_2)/\lambda_{\mathrm{opt}}$",
            ".2f",
            "vlag",
            1,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), squeeze=False)
    for position, (ax, (metric, title, fmt, cmap, center)) in enumerate(
        zip(axes[0], metrics), start=1
    ):
        matrix = (
            summary.pivot(index="r", columns="q", values=metric)
            .reindex(index=r_values, columns=q_values)
        )
        matrix.index = [_percent_label(value) for value in matrix.index]
        matrix.columns = [
            _percent_label(value) for value in matrix.columns
        ]
        if matrix.notna().any().any():
            heatmap_options = {
                "mask": matrix.isna(),
                "annot": True,
                "fmt": fmt,
                "cmap": cmap,
                "linewidths": 0.5,
                "ax": ax,
                "cbar_kws": {"shrink": 0.8},
            }
            if center is not None:
                heatmap_options["center"] = center
            sns.heatmap(
                matrix,
                **heatmap_options,
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No data",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
        ax.set_title(title)
        ax.set_xlabel(r"$q$")
        ax.set_ylabel(r"$r$")
        _bold_original_tick(ax.get_xticklabels(), original_q)
        _bold_original_tick(ax.get_yticklabels(), original_r)
        if show_progress:
            report_progress(
                f"Overview: completed heatmap {position}/{len(metrics)} "
                f"({metric})"
            )

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, output_path, dpi)
    return fig, summary


def _q_by_r_matrix(summary, configurations, metric):
    r_values, q_values = _grid_values(configurations)
    return (
        summary.pivot(index="q", columns="r", values=metric)
        .reindex(index=q_values, columns=r_values)
    )


def _mapped_text_color(cmap, color_norm, value):
    red, green, blue, _ = cmap(color_norm(value))
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "black" if luminance > 0.55 else "white"


def plot_stopping_summary_heatmap(
    configurations,
    results,
    params,
    *,
    stopping_tolerance=0.1,
    output_path=None,
    dpi=300,
    show_progress=False,
):
    """Split-cell heatmap of stopping error and target attainment."""
    if stopping_tolerance <= 0:
        raise ValueError("stopping_tolerance must be positive")

    summary = supplementary_summary_table(
        configurations,
        results,
        params,
        stopping_tolerance=stopping_tolerance,
    )
    q95 = _q_by_r_matrix(
        summary,
        configurations,
        "q95_stopping_relative_error",
    )
    coverage = _q_by_r_matrix(
        summary,
        configurations,
        "percent_within_stopping_tolerance",
    )
    r_values, q_values = _grid_values(configurations)
    original_r, original_q = _original_map_values(configurations)
    n_rows, n_cols = len(q_values), len(r_values)

    q95_values = q95.to_numpy(dtype=float)
    coverage_values = coverage.to_numpy(dtype=float)
    finite_q95 = q95_values[np.isfinite(q95_values)]
    finite_coverage = coverage_values[np.isfinite(coverage_values)]
    minimum_span = max(abs(stopping_tolerance) * 0.05, 0.001)
    q95_span = max(
        minimum_span,
        *np.abs(finite_q95 - stopping_tolerance),
    )
    q95_norm = TwoSlopeNorm(
        vmin=max(0.0, stopping_tolerance - q95_span),
        vcenter=stopping_tolerance,
        vmax=stopping_tolerance + q95_span,
    )
    coverage_target = 100 * (1 - params["alpha"])
    coverage_padding = 1.0
    coverage_min = (
        float(np.min(finite_coverage))
        if finite_coverage.size
        else coverage_target
    )
    coverage_max = (
        float(np.max(finite_coverage))
        if finite_coverage.size
        else coverage_target
    )
    coverage_norm = TwoSlopeNorm(
        vmin=max(
            0.0,
            min(coverage_min, coverage_target - coverage_padding),
        ),
        vcenter=coverage_target,
        vmax=min(
            100.0,
            max(coverage_max, coverage_target + coverage_padding),
        ),
    )
    q95_cmap = plt.get_cmap("coolwarm").copy()
    coverage_cmap = LinearSegmentedColormap.from_list(
        "coverage_diverging",
        ["#762a83", "#ffffff", "#1b7837"],
        N=257,
    )
    q95_cmap.set_bad("#e6e6e6")
    coverage_cmap.set_bad("#e6e6e6")

    upper_left = []
    lower_right = []
    diagonals = []
    for row in range(n_rows):
        for col in range(n_cols):
            upper_left.append(
                [(col, row), (col + 1, row), (col, row + 1)]
            )
            lower_right.append(
                [
                    (col + 1, row),
                    (col, row + 1),
                    (col + 1, row + 1),
                ]
            )
            diagonals.append(
                [(col + 1, row), (col, row + 1)]
            )

    fig, ax = plt.subplots(figsize=(7.5, 10))
    q95_collection = PolyCollection(
        upper_left,
        cmap=q95_cmap,
        norm=q95_norm,
        edgecolors="none",
        zorder=1,
    )
    q95_collection.set_array(np.ma.masked_invalid(q95_values.ravel()))
    coverage_collection = PolyCollection(
        lower_right,
        cmap=coverage_cmap,
        norm=coverage_norm,
        edgecolors="none",
        zorder=1,
    )
    coverage_collection.set_array(
        np.ma.masked_invalid(coverage_values.ravel())
    )
    ax.add_collection(q95_collection)
    ax.add_collection(coverage_collection)

    boundaries = [
        ((col, 0), (col, n_rows))
        for col in range(n_cols + 1)
    ]
    boundaries.extend(
        [((0, row), (n_cols, row)) for row in range(n_rows + 1)]
    )
    ax.add_collection(
        LineCollection(
            boundaries,
            colors="white",
            linewidths=0.8,
            zorder=2,
        )
    )
    ax.add_collection(
        LineCollection(
            diagonals,
            colors="white",
            linewidths=0.8,
            zorder=2,
        )
    )

    annotation_size = plt.rcParams["xtick.labelsize"]
    for row in range(n_rows):
        for col in range(n_cols):
            q95_value = q95_values[row, col]
            coverage_value = coverage_values[row, col]
            if not np.isfinite(q95_value) and not np.isfinite(
                coverage_value
            ):
                ax.text(
                    col + 0.5,
                    row + 0.5,
                    "NA",
                    ha="center",
                    va="center",
                    fontsize=annotation_size,
                    zorder=3,
                )
                continue
            if np.isfinite(q95_value):
                ax.text(
                    col + 1 / 3,
                    row + 1 / 3,
                    f"{q95_value:.3f}",
                    ha="center",
                    va="center",
                    color=_mapped_text_color(
                        q95_cmap, q95_norm, q95_value
                    ),
                    fontsize=annotation_size,
                    zorder=3,
                )
            else:
                ax.text(
                    col + 1 / 3,
                    row + 1 / 3,
                    "NA",
                    ha="center",
                    va="center",
                    fontsize=annotation_size,
                    zorder=3,
                )
            if np.isfinite(coverage_value):
                ax.text(
                    col + 2 / 3,
                    row + 2 / 3,
                    f"{coverage_value:.1f}%",
                    ha="center",
                    va="center",
                    color=_mapped_text_color(
                        coverage_cmap,
                        coverage_norm,
                        coverage_value,
                    ),
                    fontsize=annotation_size,
                    zorder=3,
                )
            else:
                ax.text(
                    col + 2 / 3,
                    row + 2 / 3,
                    "NA",
                    ha="center",
                    va="center",
                    fontsize=annotation_size,
                    zorder=3,
                )

    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks(
        np.arange(n_cols) + 0.5,
        [_percent_label(value) for value in r_values],
    )
    ax.set_yticks(
        np.arange(n_rows) + 0.5,
        [_percent_label(value) for value in q_values],
    )
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$q$")
    ax.tick_params(axis="both", length=0)
    _bold_original_tick(ax.get_xticklabels(), original_r)
    _bold_original_tick(ax.get_yticklabels(), original_q)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.subplots_adjust(left=0.14, right=0.97, top=0.91, bottom=0.22)
    fig.canvas.draw()
    grid_position = ax.get_position()
    q95_colorbar_axis = fig.add_axes(
        [
            grid_position.x0,
            grid_position.y0 - 0.075,
            grid_position.width,
            0.018,
        ]
    )
    coverage_colorbar_axis = fig.add_axes(
        [
            grid_position.x0,
            grid_position.y0 - 0.155,
            grid_position.width,
            0.018,
        ]
    )
    q95_colorbar = fig.colorbar(
        q95_collection,
        cax=q95_colorbar_axis,
        orientation="horizontal",
    )
    q95_colorbar.set_label(
        "upper-left: 95th percentile relative error"
    )
    q95_colorbar.ax.xaxis.set_label_position("top")
    q95_colorbar.ax.axvline(
        stopping_tolerance,
        color=RED,
        lw=1.2,
    )
    coverage_colorbar = fig.colorbar(
        coverage_collection,
        cax=coverage_colorbar_axis,
        orientation="horizontal",
    )
    coverage_colorbar.set_label(
        "lower-right: simulations achieving relative error "
        f"≤ {stopping_tolerance:g} (%)"
    )
    coverage_ticks = [
        tick
        for tick in coverage_colorbar.get_ticks()
        if coverage_norm.vmin <= tick <= coverage_norm.vmax
    ]
    coverage_colorbar.set_ticks(sorted({*coverage_ticks, coverage_target}))
    coverage_colorbar.ax.xaxis.set_label_position("top")

    if show_progress:
        report_progress(
            "Supplementary stopping summary: completed "
            f"{n_rows * n_cols} split cells"
        )
    _save(fig, output_path, dpi)
    return fig, summary


def _plot_boxplot_grid(
    configurations,
    results,
    value_key,
    reference_for,
    x_label,
    reference_label,
    plot_name,
    *,
    output_path=None,
    dpi=300,
    integer_ticks=False,
    show_progress=False,
):
    r_values, q_values = _grid_values(configurations)
    original_r, original_q = _original_map_values(configurations)
    fig, axes = plt.subplots(
        len(q_values),
        len(r_values),
        figsize=(13, 14),
        sharex=False,
        sharey=False,
        squeeze=False,
    )
    for row, q in enumerate(q_values):
        for col, r in enumerate(r_values):
            ax = axes[row, col]
            config = _config(configurations, r, q)
            result = results[(float(r), float(q))]
            values = np.asarray(result[value_key], dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                ax.boxplot(
                    values,
                    vert=False,
                    positions=[0],
                    widths=0.55,
                    showfliers=False,
                    patch_artist=True,
                    manage_ticks=False,
                    boxprops={
                        "facecolor": CYAN,
                        "edgecolor": "black",
                        "alpha": 0.5,
                        "linewidth": 0.8,
                    },
                    medianprops={"color": "black", "linewidth": 1.2},
                    whiskerprops={"color": "black", "linewidth": 0.8},
                    capprops={"color": "black", "linewidth": 0.8},
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
            reference = float(reference_for(config))
            ax.axvline(reference, color=RED, lw=1.2)
            ax.set_ylim(-0.8, 0.8)
            ax.set_yticks([])
            ax.grid(False, axis="y")
            ax.margins(x=0.03)
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=4, integer=integer_ticks)
            )
            if integer_ticks:
                ax.ticklabel_format(style="plain", axis="x")
            _mark_panel(
                ax,
                r,
                q,
                row,
                col,
                len(values),
                None,
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            if row == len(q_values) - 1:
                ax.set_xlabel(x_label)
            _report_panel_progress(
                plot_name,
                row,
                col,
                len(q_values),
                len(r_values),
                r,
                q,
                show_progress,
            )

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=RED,
                lw=1.2,
                label=reference_label,
            )
        ],
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 0.975),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, output_path, dpi)
    return fig


def plot_sample_size_boxplot_grid(
    configurations,
    results,
    params,
    *,
    output_path=None,
    dpi=300,
    show_progress=False,
):
    """Supplementary q-by-r boxplots of realized sample size."""

    def reference_for(config):
        return int(np.ceil(config.n_min))

    return _plot_boxplot_grid(
        configurations,
        results,
        "n",
        reference_for,
        r"$n$",
        r"$n_{\min}$",
        "Supplementary sample-size boxplots",
        output_path=output_path,
        dpi=dpi,
        integer_ticks=True,
        show_progress=show_progress,
    )


def plot_allocation_boxplot_grid(
    configurations,
    results,
    *,
    output_path=None,
    dpi=300,
    show_progress=False,
):
    """Supplementary q-by-r boxplots of realized sample allocation."""
    return _plot_boxplot_grid(
        configurations,
        results,
        "ratio",
        lambda config: config.lambda_opt,
        r"$n_1/n_2$",
        r"$\lambda_{\mathrm{opt}}$",
        "Supplementary allocation boxplots",
        output_path=output_path,
        dpi=dpi,
        show_progress=show_progress,
    )


def _plot_ratio_heatmap(
    configurations,
    summary,
    metric,
    colorbar_label,
    *,
    output_path=None,
    dpi=300,
):
    matrix = _q_by_r_matrix(summary, configurations, metric)
    r_values, q_values = _grid_values(configurations)
    original_r, original_q = _original_map_values(configurations)
    display_matrix = matrix.copy()
    display_matrix.index = [
        _percent_label(value) for value in q_values
    ]
    display_matrix.columns = [
        _percent_label(value) for value in r_values
    ]

    fig, ax = plt.subplots(figsize=(7.5, 9))
    finite = matrix.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size:
        span = max(float(np.max(np.abs(finite - 1))), 0.05)
        sns.heatmap(
            display_matrix,
            mask=display_matrix.isna(),
            annot=True,
            fmt=".2f",
            cmap="vlag",
            vmin=1 - span,
            vmax=1 + span,
            center=1,
            linewidths=0.5,
            square=True,
            ax=ax,
            cbar_kws={
                "label": colorbar_label,
                "shrink": 0.8,
            },
        )
    else:
        ax.set_xlim(0, len(r_values))
        ax.set_ylim(len(q_values), 0)
        ax.set_xticks(
            np.arange(len(r_values)) + 0.5,
            display_matrix.columns,
        )
        ax.set_yticks(
            np.arange(len(q_values)) + 0.5,
            display_matrix.index,
        )
        ax.text(
            0.5,
            0.5,
            "No data",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$q$")
    ax.tick_params(axis="both", length=0)
    _bold_original_tick(ax.get_xticklabels(), original_r)
    _bold_original_tick(ax.get_yticklabels(), original_q)
    fig.tight_layout()
    _save(fig, output_path, dpi)
    return fig


def plot_sample_size_bound_ratio_heatmap(
    configurations,
    results,
    params,
    *,
    output_path=None,
    dpi=300,
):
    """Heatmap of median realized n divided by rounded-up n_min."""
    summary = supplementary_summary_table(
        configurations,
        results,
        params,
        stopping_tolerance=params["eps"],
    )
    figure = _plot_ratio_heatmap(
        configurations,
        summary,
        "median_n_over_n_min",
        r"median realized sample size / $n_{\min}$",
        output_path=output_path,
        dpi=dpi,
    )
    return figure, summary


def plot_allocation_ratio_heatmap(
    configurations,
    results,
    params,
    *,
    output_path=None,
    dpi=300,
):
    """Heatmap of median realized allocation divided by lambda_opt."""
    summary = supplementary_summary_table(
        configurations,
        results,
        params,
        stopping_tolerance=params["eps"],
    )
    figure = _plot_ratio_heatmap(
        configurations,
        summary,
        "median_allocation_over_lambda_opt",
        r"median realized allocation / $\lambda_{\mathrm{opt}}$",
        output_path=output_path,
        dpi=dpi,
    )
    return figure, summary
