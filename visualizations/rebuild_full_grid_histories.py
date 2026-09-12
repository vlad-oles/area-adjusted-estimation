"""Extend capped grid caches to each panel's full common simulation history.

Existing complete histories are reused after source validation. Other panels
are streamed from their archives, retaining at most the smallest observed
sample size. Every overlapping percentile and terminal statistic must match
the existing cache before the new ``steps=all`` cache becomes visible.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from collections import deque
import io
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualizations import grid_plotting as plotting


def initialize_worker(fast_gzip):
    if not fast_gzip:
        return
    runtime = Path(__file__).resolve().parent / ".history_rebuild_runtime"
    sys.path.insert(0, str(runtime))
    from isal import igzip
    original_open = plotting.tarfile.open

    @contextmanager
    def open_archive(name=None, mode="r", **kwargs):
        if mode == "r|gz":
            with igzip.open(name, "rb") as decompressed:
                with original_open(fileobj=decompressed, mode="r|", **kwargs) as archive:
                    yield archive
        else:
            with original_open(name, mode, **kwargs) as archive:
                yield archive

    plotting.tarfile.open = open_archive


def read_cache(path):
    with np.load(path, allow_pickle=False) as cache:
        return {key: cache[key].copy() for key in cache.files}



def source_archive(config):
    return plotting._choose_source(config, "archive")[1]


def existing_cache_path(cache_dir, config, steps):
    current = plotting._cache_path(cache_dir, config, None, steps)
    if current.is_file():
        return current
    return plotting._legacy_cache_path(cache_dir, config, None, steps)


def validate_source(cache, config, expected_replications):
    expected = plotting._archive_fingerprint(source_archive(config), config)
    np.testing.assert_array_equal(cache["fingerprint"], expected)
    np.testing.assert_array_equal(
        cache["relative_error_quantile_levels"],
        plotting.RELATIVE_ERROR_QUANTILE_LEVELS,
    )
    if (
        len(cache["n"]) != expected_replications
        or int(cache["source_count"]) != expected_replications
        or int(cache["skipped"]) != 0
        or len(np.unique(cache["replications"])) != expected_replications
    ):
        raise ValueError(f"Incomplete source cache for q={config.q}, r={config.r}")
    history = cache["relative_error_quantiles"]
    if history.shape != (len(plotting.RELATIVE_ERROR_QUANTILE_LEVELS), len(cache["q95_relative_error"])):
        raise ValueError("Unexpected percentile cache shape")


def validate_overlap(full, capped):
    for key in (
        "fingerprint", "replications", "n", "ratio", "terminal_relative_error",
        "relative_error_quantile_levels", "source_count", "skipped",
    ):
        np.testing.assert_array_equal(full[key], capped[key], err_msg=key)
    overlap = len(capped["q95_relative_error"])
    if len(full["q95_relative_error"]) < overlap:
        raise ValueError("Rebuilt cache lost existing history")
    np.testing.assert_array_equal(
        full["relative_error_quantiles"][:, :overlap],
        capped["relative_error_quantiles"],
        err_msg="Existing percentile history changed",
    )
    np.testing.assert_array_equal(
        full["q95_relative_error"][:overlap], capped["q95_relative_error"],
        err_msg="Existing 95th-percentile history changed",
    )


def atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".full-history-", suffix=".npz", dir=destination.parent
    )
    os.close(descriptor)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_threaded_history(config, tail_limit, parser_workers=4, max_replications=None, progress_callback=None):
    """Read archive members sequentially and parse a bounded queue in order."""
    fingerprint = plotting._archive_fingerprint(source_archive(config), config)
    replications, sample_sizes, ratios, terminal_errors, trajectories = [], [], [], [], []

    def parse_member(data):
        frame = plotting._read_replication_csv(io.BytesIO(data))
        return plotting._summarize_replication(frame, config, tail_limit)

    def consume(replication, future):
        n, ratio, terminal, relative = future.result()
        replications.append(replication)
        sample_sizes.append(n)
        ratios.append(ratio)
        terminal_errors.append(terminal)
        trajectories.append(relative)
        if progress_callback is not None and len(replications) % 1000 == 0:
            progress_callback(len(replications))

    queued = deque()
    source_count = 0
    with ThreadPoolExecutor(max_workers=parser_workers) as executor:
        with plotting.tarfile.open(source_archive(config), mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                try:
                    replication = plotting._replication_number(member.name)
                except ValueError:
                    continue
                if max_replications is not None and source_count >= max_replications:
                    break
                source_count += 1
                with archive.extractfile(member) as source:
                    data = source.read()
                queued.append((replication, executor.submit(parse_member, data)))
                if len(queued) >= 2 * parser_workers:
                    consume(*queued.popleft())
            while queued:
                consume(*queued.popleft())
    np.testing.assert_array_equal(
        fingerprint, plotting._archive_fingerprint(source_archive(config), config),
        err_msg="Archive changed while reading",
    )
    if not trajectories:
        raise ValueError("No finite simulation trajectories")
    history = min(map(len, trajectories))
    levels = plotting.RELATIVE_ERROR_QUANTILE_LEVELS.copy()
    quantiles = np.empty((len(levels), history), dtype=np.float32)
    for lo in range(0, history, 256):
        hi = min(history, lo + 256)
        block = np.stack([values[lo:hi] for values in trajectories])
        quantiles[:, lo:hi] = np.quantile(block, levels, axis=0, overwrite_input=True)
    q95_index = int(np.flatnonzero(np.isclose(levels, 0.95))[0])
    return {
        "fingerprint": fingerprint,
        "replications": np.asarray(replications, dtype=np.int32),
        "n": np.asarray(sample_sizes, dtype=np.int32),
        "ratio": np.asarray(ratios, dtype=float),
        "terminal_relative_error": np.asarray(terminal_errors, dtype=float),
        "q95_relative_error": quantiles[q95_index].copy(),
        "relative_error_quantile_levels": levels,
        "relative_error_quantiles": quantiles,
        "source_count": np.asarray(source_count),
        "skipped": np.asarray(0),
    }


def rebuild_one(record, cache_dir, source_cap, expected_replications, parser_workers):
    config = SimpleNamespace(**record)
    cache_dir = Path(cache_dir)
    capped_path = existing_cache_path(cache_dir, config, source_cap)
    destination = plotting._cache_path(cache_dir, config, None, None)
    capped = read_cache(capped_path)
    validate_source(capped, config, expected_replications)
    label = f"q={100 * config.q:g}%, r={100 * config.r:g}%"
    started = time.perf_counter()
    # Any common finite history is no longer than the smallest total n.
    # This upper bound remains valid even if an input has more than one
    # initially undefined area estimate.
    tail_limit = int(capped["n"].min())
    plotting.report_progress(f"Rebuilding {label}: retain at most {tail_limit:,} estimates")
    with tempfile.TemporaryDirectory(prefix="full-history-", dir=cache_dir) as temporary:
        result = load_threaded_history(
            config, tail_limit, parser_workers=parser_workers,
            progress_callback=lambda count: plotting.report_progress(
                f"{label}: read {count:,}/{expected_replications:,} simulations"
            ),
        )
        rebuilt_path = plotting._cache_path(Path(temporary), config, None, tail_limit)
        rebuilt_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rebuilt_path, **result)
        if not rebuilt_path.is_file():
            raise RuntimeError(f"Source did not finish cleanly for {label}")
        full = read_cache(rebuilt_path)
        validate_source(full, config, expected_replications)
        validate_overlap(full, capped)
        # In these simulations the first row has no area estimate: the first
        # finite estimate follows the initial draw from each of the two strata.
        if len(full["q95_relative_error"]) != tail_limit - 1:
            raise ValueError(f"Unexpected first finite estimate for {label}")
        atomic_copy(rebuilt_path, destination)
    seconds = time.perf_counter() - started
    history = len(result["q95_relative_error"])
    plotting.report_progress(
        f"Completed {label}: {history:,} estimates; existing values match exactly; {seconds:.1f}s"
    )
    return {"q": config.q, "r": config.r, "history": history, "seconds": seconds}


def main():
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=Path, default=repository / "simulations")
    parser.add_argument("--cache-dir", type=Path, default=repository / "visualizations/grid_plot_cache")
    parser.add_argument("--source-cap", type=int, default=10_000)
    parser.add_argument("--expected-replications", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=1,
                        help="Archive readers in parallel; each may retain up to 4 GB")
    parser.add_argument("--parser-workers", type=int, default=4,
                        help="CSV parser threads for each archive reader")
    parser.add_argument("--memory-budget-gb", type=float, default=8.0,
                        help="Maximum combined trajectory storage for active readers")
    parser.add_argument("--fast-gzip", action="store_true",
                        help="Use the optional local isal runtime for gzip decompression")
    parser.add_argument("--max-cells", type=int, default=None,
                        help="Limit archive rebuilds for benchmarking; complete caches are still reused")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.source_cap < 1 or args.memory_budget_gb <= 0 or args.parser_workers < 1:
        parser.error("workers, source-cap and memory-budget-gb must be positive")
    _, _, configurations = plotting.build_configurations(args.simulations)
    pending = []
    reused = 0
    existing = 0
    for config in configurations.itertuples(index=False):
        capped_path = existing_cache_path(args.cache_dir, config, args.source_cap)
        destination = plotting._cache_path(args.cache_dir, config, None, None)
        capped = read_cache(capped_path)
        validate_source(capped, config, args.expected_replications)
        existing_full = existing_cache_path(args.cache_dir, config, None)
        if existing_full.is_file():
            full = read_cache(existing_full)
            validate_source(full, config, args.expected_replications)
            validate_overlap(full, capped)
            if len(full["q95_relative_error"]) != int(full["n"].min()) - 1:
                raise ValueError(f"Incomplete purported full cache: {destination}")
            existing += 1
        elif len(capped["q95_relative_error"]) < args.source_cap:
            if len(capped["q95_relative_error"]) != int(capped["n"].min()) - 1:
                raise ValueError(f"Unexpected first finite estimate: {capped_path}")
            if not args.dry_run:
                atomic_copy(capped_path, destination)
            reused += 1
        else:
            record = config._asdict()
            record["archive_path"] = source_archive(config)
            record["_memory_bytes"] = int(capped["n"].min()) * len(capped["n"]) * 4
            pending.append(record)
    pending.sort(key=lambda record: Path(record["archive_path"]).stat().st_size, reverse=True)
    if args.max_cells is not None:
        pending = pending[:args.max_cells]
    archive_gb = sum(Path(record["archive_path"]).stat().st_size for record in pending) / 1e9
    plotting.report_progress(
        f"Full histories: {existing} already valid, {reused} reusable, "
        f"{len(pending)} archives to rebuild ({archive_gb:.1f} GB compressed)"
    )
    if args.dry_run or not pending:
        return
    started = time.perf_counter()
    memory_budget = args.memory_budget_gb * 1e9
    if any(record["_memory_bytes"] > memory_budget for record in pending):
        parser.error("memory-budget-gb is smaller than the largest individual history")
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker,
        initargs=(args.fast_gzip,),
    ) as executor:
        active = {}
        while pending or active:
            active_bytes = sum(record["_memory_bytes"] for record in active.values())
            while pending and len(active) < args.workers:
                next_index = next(
                    (index for index, record in enumerate(pending)
                     if active_bytes + record["_memory_bytes"] <= memory_budget),
                    None,
                )
                if next_index is None:
                    break
                record = pending.pop(next_index)
                future = executor.submit(
                    rebuild_one, record, str(args.cache_dir),
                    args.source_cap, args.expected_replications, args.parser_workers,
                )
                active[future] = record
                active_bytes += record["_memory_bytes"]
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                future.result()
                del active[future]
    plotting.report_progress(f"All requested full histories complete in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
