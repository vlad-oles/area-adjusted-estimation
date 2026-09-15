"""Helpers for grids of mapped rare-class proportion r and omission ratio q.

All configuration fields and displayed labels use r=N1/N and q=p2*N2/N1.
Legacy archives and caches use the opposite symbols. They are resolved at the
storage boundary, without renaming old results or rerunning simulations.
"""

from pathlib import Path
from datetime import datetime
import io
import json
import operator
import re
import tarfile
import time
import warnings

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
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
RELATIVE_ERROR_BAND_LEVELS = np.asarray(
    [*np.linspace(0.0, 0.9, 10), 0.95, 1.0], dtype=np.float64
)
RELATIVE_ERROR_QUANTILE_LEVELS = RELATIVE_ERROR_BAND_LEVELS[1:]
CACHE_VERSION = 2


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
             if path.is_dir() or Path(f"{path}.tar.gz").is_file()),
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
            n_min = (
                z / eps * (n1 * sd1 + n2 * sd2) / true_area
            ) ** 2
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
                    "p1": p1,
                    "p2": p2,
                    "N1": n1,
                    "N2": n2,
                    "true_area": true_area,
                    "n_min": n_min,
                    "lambda_opt": lambda_opt,
                    "sim_dir": sim_dir,
                    "archive_path": Path(f"{sim_dir}.tar.gz"),
                    "legacy_sim_dir": legacy_sim_dir,
                    "legacy_archive_path": Path(f"{legacy_sim_dir}.tar.gz"),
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


def _archive_path(config):
    configured = getattr(config, "archive_path", None)
    if configured is not None:
        return Path(configured)
    return Path(f"{config.sim_dir}.tar.gz")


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
        legacy.append(("archive", Path(legacy_archive)))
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
            with tarfile.open(source_path, mode="r|gz") as archive:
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
        except (EOFError, OSError, RuntimeError, tarfile.TarError) as error:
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
        ax.set_ylabel(
            _facet_parameter_label("q", q, original_q) + f"\n{y_label}"
        )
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
    """Plot 3: relative-error percentile bands in q-by-r facets."""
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
                x = np.arange(panel_history)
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
                ax.plot(x, curve, color=RED, lw=1.2, zorder=4)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                )
            ax.axhline(
                eps, color="k", lw=0.8, ls=(0, (3, 2)), zorder=5
            )
            ax.grid(True, color="white", lw=0.4, alpha=0.7, zorder=3)
            ax.set_xlim(max(panel_history - 1, 1), 0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            _mark_panel(
                ax,
                r,
                q,
                row,
                col,
                len(result["n"]),
                "relative error",
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            if row == len(q_values) - 1:
                ax.set_xlabel("# iterations until stopping")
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
    fig.tight_layout(rect=(0, 0, 1, 0.86))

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
    colorbar.ax.axvline(0.95, color=RED, lw=1.5)
    colorbar.ax.set_title(
        "percentile of relative error", fontsize=9, pad=3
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
                ax.axvline(
                    np.median(values),
                    color="k",
                    lw=1.2,
                    ls=(0, (2, 2)),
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
            ax.axvline(config.n_min, color=RED, lw=1.2)
            ax.margins(x=0.03)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            _mark_panel(
                ax, r, q, row, col, len(values), "# simulations",
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            if row == len(q_values) - 1:
                ax.set_xlabel(r"$n$")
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
                color="k",
                lw=1.2,
                ls=(0, (2, 2)),
                label="median",
            ),
            Line2D([0], [0], color=RED, lw=1.2, label=r"$n_{\min}$"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.965),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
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
    """Plot 5: original raw n1:n2 count histograms in q-by-r facets."""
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
                ax.axvline(
                    np.median(values),
                    color="k",
                    lw=1.2,
                    ls=(0, (2, 2)),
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
            ax.axvline(config.lambda_opt, color=RED, lw=1.2)
            ax.margins(x=0.03)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            _mark_panel(
                ax, r, q, row, col, len(values), "# simulations",
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            if row == len(q_values) - 1:
                ax.set_xlabel(r"$n_1:n_2$")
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
                color="k",
                lw=1.2,
                ls=(0, (2, 2)),
                label="median",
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
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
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
