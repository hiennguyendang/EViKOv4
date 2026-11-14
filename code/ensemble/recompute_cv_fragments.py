"""Recompute selected CV config IDs in the local evaluation environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
import run_full_pool_5seed_exhaustive as core  # noqa: E402

ID_PATTERN = re.compile(rb'"config_id"\s*:\s*"([0-9a-f]{16})"')


def read_ids(path: Path, valid_ids: set[str]) -> set[str]:
    result = set()
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if not line.endswith(b"\n"):
                raise ValueError(f"Unterminated result row at {path}:{line_number}")
            matches = ID_PATTERN.findall(line)
            if len(matches) != 1:
                raise ValueError(f"Invalid config_id at {path}:{line_number}")
            cid = matches[0].decode("ascii")
            if cid not in valid_ids:
                raise ValueError(f"Unknown config_id {cid} in {path}")
            result.add(cid)
    return result


def load_probabilities(output_dir: Path, validation: pd.DataFrame) -> dict[int, np.ndarray]:
    labels = validation["kl_grade"].to_numpy(dtype=np.int64)
    expected_sample_ids = core.sample_ids(validation)
    by_seed = {}
    for seed in core.SEEDS:
        candidate_probs = []
        for candidate in core.CANDIDATES:
            path = output_dir / "candidate_predictions" / "validation" / f"{candidate['key']}_seed{seed}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing local validation prediction cache: {path}")
            with np.load(path, allow_pickle=False) as cache:
                if not np.array_equal(cache["sample_ids"].astype(str), expected_sample_ids):
                    raise ValueError(f"Validation sample order mismatch: {path}")
                if not np.array_equal(cache["labels"].astype(np.int64), labels):
                    raise ValueError(f"Validation labels mismatch: {path}")
                probs = np.asarray(cache["probs"], dtype=np.float32)
                if probs.shape != (len(validation), 5):
                    raise ValueError(f"Invalid probability shape in {path}: {probs.shape}")
                candidate_probs.append(probs)
        by_seed[seed] = np.stack(candidate_probs, axis=0)
    return by_seed


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-output", type=Path, required=True)
    parser.add_argument("--other-journal", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--methods", nargs="+",
        default=["decision_tree_d2", "mlp_tiny_h4_a1", "random_forest_64_d3"],
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    main_output = args.main_output.resolve()
    other_journal = args.other_journal.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    journal = output_dir / "cv_config_results.jsonl"
    manifest_path = output_dir / "recompute_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Recompute manifest already exists: {manifest_path}")

    configs = core.enumerate_configs()
    spec_by_id = {core.config_id(m, method): (m, method) for m, method in configs}
    valid_ids = set(spec_by_id)
    main_journal = main_output / "cv_config_results.jsonl"
    main_ids = read_ids(main_journal, valid_ids)
    other_ids = read_ids(other_journal, valid_ids)
    methods = set(args.methods)
    unknown_methods = methods - set(core.ALL_METHODS)
    if unknown_methods:
        parser.error(f"Unknown methods: {sorted(unknown_methods)}")
    target_ids = {
        cid for cid in (other_ids - main_ids)
        if spec_by_id[cid][1] in methods
    }
    if not target_ids:
        raise RuntimeError("No other-source-only configs match the requested methods")
    already_done: set[str] = set()
    if journal.exists():
        already_done = read_ids(journal, target_ids)
    remaining_ids = target_ids - already_done
    print(
        f"Recompute target: {len(target_ids)} friend-only IDs; "
        f"{len(already_done)} already checkpointed; {len(remaining_ids)} remain; "
        f"methods={sorted(methods)}; workers={args.workers}",
        flush=True,
    )

    validation, _test, csv_hash = core.load_splits(core.CSV_PATH)
    if csv_hash != core.EXPECTED_CSV_SHA256:
        raise RuntimeError("Local CSV hash changed")
    folds_path = main_output / "validation_grouped_stratified_4fold_repeats5_seed42-46.json"
    folds_payload = json.loads(folds_path.read_text(encoding="utf-8"))
    if folds_payload.get("csv_sha256") != csv_hash:
        raise RuntimeError("CV fold metadata does not match the pinned CSV")
    val_probs = load_probabilities(main_output, validation)
    labels = validation["kl_grade"].to_numpy(dtype=np.int64)
    remaining = [spec_by_id[cid] for cid in target_ids if cid not in already_done]

    manifest = {
        "purpose": "local-environment recomputation for friend-only version-sensitive meta-learners",
        "source_main_journal": str(main_journal),
        "source_main_journal_sha256": sha256_file(main_journal),
        "source_other_journal": str(other_journal),
        "source_other_journal_sha256": sha256_file(other_journal),
        "target_config_ids": sorted(target_ids),
        "target_count": len(target_ids), "methods": sorted(methods),
        "workers": args.workers, "executor": "ProcessPoolExecutor",
        "native_threads_per_worker": 1, "max_in_flight": max(1, args.workers * 2),
        "python_version": sys.version,
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "status": "running", "completed_ids": len(already_done),
        "remaining_ids": len(remaining),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending_iter = iter(remaining)
    max_in_flight = max(1, args.workers * 2)
    completed = len(already_done)
    initial_completed = completed
    started = time.monotonic()
    next_log = ((completed // 100) + 1) * 100

    with threadpool_limits(limits=1):
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=core.initialize_cv_process_worker,
            initargs=(val_probs, labels, folds_payload),
        ) as pool:
            in_flight = {}

            def submit_next() -> bool:
                try:
                    members, method = next(pending_iter)
                except StopIteration:
                    return False
                future = pool.submit(core.evaluate_config_cv_in_process, members, method)
                in_flight[future] = (members, method)
                return True

            for _ in range(min(max_in_flight, len(remaining))):
                submit_next()
            while in_flight:
                finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in finished:
                    expected = in_flight.pop(future)
                    row = future.result()
                    if row["config_id"] != core.config_id(*expected):
                        raise RuntimeError("Worker returned a mismatched config_id")
                    core.save_jsonl_append(journal, row)
                    already_done.add(row["config_id"])
                    completed += 1
                    if completed >= next_log or completed == len(target_ids):
                        elapsed = time.monotonic() - started
                        print(
                            f"Recomputed {completed}/{len(target_ids)}; "
                            f"{(completed-initial_completed)/max(elapsed,1e-6):.2f} cfg/s; "
                            f"elapsed={elapsed/3600:.2f} h",
                            flush=True,
                        )
                        manifest.update(
                            completed_ids=completed,
                            remaining_ids=len(target_ids) - completed,
                            updated_unix=time.time(),
                        )
                        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                        next_log = ((completed // 100) + 1) * 100
                    submit_next()

    manifest.update(
        status="complete", completed_ids=len(already_done), remaining_ids=0,
        output_journal=str(journal), output_journal_sha256=sha256_file(journal),
        completed_unix=time.time(),
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Recomputation complete: {journal}", flush=True)


if __name__ == "__main__":
    main()
