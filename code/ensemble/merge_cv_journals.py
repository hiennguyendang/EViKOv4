"""Validate and merge the forward/reverse exhaustive ensemble CV journals."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

CANDIDATES = (
    "densenet_moco_full", "resnet18_moco_full", "3dino_native_full_ft",
    "vitl_imagenet21k_full_ft", "3dino_adaptformer", "3dino_convpass",
    "3dino_dvpt", "3dino_davpt_b2_c050", "3dino_densebus_concat",
    "3dino_densebus_weighted_sum", "3dino_densebus_concat_davpt",
    "3dino_densebus_weighted_sum_davpt",
)
METHODS = (
    "hard_vote", "soft_mean", "soft_median", "weighted_soft",
    "weighted_soft_per_class", "logistic_c01", "mlp_tiny_h4_a1",
    "decision_tree_d2", "random_forest_64_d3",
)
VERSION_SENSITIVE_METHODS = {
    "decision_tree_d2", "mlp_tiny_h4_a1", "random_forest_64_d3",
}
SEEDS = (42, 43, 44, 45, 46)
ID_PATTERN = re.compile(rb'"config_id"\s*:\s*"([0-9a-f]{16})"')


def config_id(members: tuple[int, ...], method: str) -> str:
    payload = json.dumps(
        {"members": [CANDIDATES[i] for i in members], "method": method},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def expected_configs() -> dict[str, tuple[tuple[int, ...], str]]:
    configs = {}
    for size in range(1, len(CANDIDATES) + 1):
        for members in itertools.combinations(range(len(CANDIDATES)), size):
            methods = ("single_model",) if size == 1 else METHODS
            for method in methods:
                configs[config_id(members, method)] = (members, method)
    if len(configs) != 36_759:
        raise RuntimeError(f"Expected 36,759 canonical configs; generated {len(configs)}")
    return configs


def scan_ids(path: Path, valid_ids: set[str]) -> tuple[set[str], dict[str, int]]:
    seen: set[str] = set()
    stats = {"rows": 0, "duplicate_rows": 0, "malformed_id_lines": 0, "outside_ids": 0}
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if not line.endswith(b"\n"):
                raise ValueError(f"Journal has an unterminated row at line {line_number}: {path}")
            found = ID_PATTERN.findall(line)
            if len(found) != 1:
                stats["malformed_id_lines"] += 1
                continue
            cid = found[0].decode("ascii")
            stats["rows"] += 1
            if cid not in valid_ids:
                stats["outside_ids"] += 1
            if cid in seen:
                stats["duplicate_rows"] += 1
            seen.add(cid)
    if stats["malformed_id_lines"] or stats["outside_ids"] or stats["duplicate_rows"]:
        raise ValueError(f"Journal ID validation failed for {path}: {stats}")
    return seen, stats


def validate_row(row: dict[str, Any], cid: str, spec: tuple[tuple[int, ...], str]) -> None:
    members, method = spec
    expected_names = [CANDIDATES[i] for i in members]
    if row.get("config_id") != cid:
        raise ValueError(f"JSON config_id mismatch for {cid}")
    if row.get("member_indices") != list(members) or row.get("members") != expected_names:
        raise ValueError(f"Member metadata mismatch for {cid}")
    if row.get("method") != method:
        raise ValueError(f"Method metadata mismatch for {cid}")
    for metric in ("val_accuracy_mean", "val_kappa_mean"):
        value = row.get(metric)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid ranking metric {metric} for {cid}: {value!r}")
    per_seed = row.get("per_seed")
    if not isinstance(per_seed, dict) or set(per_seed) != {str(seed) for seed in SEEDS}:
        raise ValueError(f"Per-seed metrics missing or malformed for {cid}")


def compare_values(left: Any, right: Any, path: str = "") -> tuple[int, float]:
    """Return mismatch count and largest finite numeric delta."""
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return 1, math.inf
        mismatches = 0
        max_delta = 0.0
        for key in left:
            count, delta = compare_values(left[key], right[key], f"{path}.{key}")
            mismatches += count
            max_delta = max(max_delta, delta)
        return mismatches, max_delta
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return 1, math.inf
        mismatches = 0
        max_delta = 0.0
        for index, (a, b) in enumerate(zip(left, right)):
            count, delta = compare_values(a, b, f"{path}[{index}]")
            mismatches += count
            max_delta = max(max_delta, delta)
        return mismatches, max_delta
    if isinstance(left, bool) or isinstance(right, bool):
        return (0, 0.0) if left == right else (1, math.inf)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if math.isnan(float(left)) and math.isnan(float(right)):
            return 0, 0.0
        delta = abs(float(left) - float(right))
        return (0, delta) if math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12) else (1, delta)
    return (0, 0.0) if left == right else (1, math.inf)


def difference_samples(left: Any, right: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        out = []
        for key in left:
            out.extend(difference_samples(left[key], right[key], f"{path}.{key}"))
            if len(out) >= 8:
                return out[:8]
        return out
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        out = []
        for index, (a, b) in enumerate(zip(left, right)):
            out.extend(difference_samples(a, b, f"{path}[{index}]"))
            if len(out) >= 8:
                return out[:8]
        return out
    count, _ = compare_values(left, right, path)
    return [(path, left, right)] if count else []


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-journal", type=Path, required=True)
    parser.add_argument("--friend-journal", type=Path, required=True)
    parser.add_argument(
        "--recomputed-journal", type=Path, required=True,
        help="local-environment results for friend-only version-sensitive meta-learners",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    main_path = args.main_journal.resolve()
    friend_path = args.friend_journal.resolve()
    recomputed_path = args.recomputed_journal.resolve()
    output_path = args.output.resolve()
    manifest_path = output_path.with_name(output_path.stem + "_merge_manifest.json")
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite merge output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    expected = expected_configs()
    valid_ids = set(expected)
    main_ids, main_stats = scan_ids(main_path, valid_ids)
    friend_ids, friend_stats = scan_ids(friend_path, valid_ids)
    missing = valid_ids - (main_ids | friend_ids)
    if missing:
        raise RuntimeError(f"Cannot merge incomplete search: {len(missing)} config IDs are missing")
    overlap = main_ids & friend_ids
    sensitive_friend_only = {
        cid for cid in (friend_ids - main_ids)
        if expected[cid][1] in VERSION_SENSITIVE_METHODS
    }
    recomputed_ids, recomputed_stats = scan_ids(recomputed_path, valid_ids)
    if recomputed_ids != sensitive_friend_only:
        missing_recomputed = sensitive_friend_only - recomputed_ids
        unexpected_recomputed = recomputed_ids - sensitive_friend_only
        raise RuntimeError(
            "Recomputed journal does not exactly cover the friend-only version-sensitive configs: "
            f"expected={len(sensitive_friend_only)}, actual={len(recomputed_ids)}, "
            f"missing={len(missing_recomputed)}, unexpected={len(unexpected_recomputed)}"
        )
    recompute_manifest_path = recomputed_path.with_name("recompute_manifest.json")
    if not recompute_manifest_path.is_file():
        raise FileNotFoundError(f"Missing recomputation manifest: {recompute_manifest_path}")
    recompute_manifest = json.loads(recompute_manifest_path.read_text(encoding="utf-8"))
    if recompute_manifest.get("status") != "complete":
        raise RuntimeError(f"Recomputation is not complete: {recompute_manifest.get('status')}")
    if recompute_manifest.get("source_main_journal_sha256") != file_sha256(main_path):
        raise RuntimeError("Recomputation used a different main journal")
    if recompute_manifest.get("source_other_journal_sha256") != file_sha256(friend_path):
        raise RuntimeError("Recomputation used a different friend journal")
    if set(recompute_manifest.get("target_config_ids", [])) != sensitive_friend_only:
        raise RuntimeError("Recomputation manifest target IDs differ from required friend-only overrides")
    if recompute_manifest.get("output_journal_sha256") != file_sha256(recomputed_path):
        raise RuntimeError("Recomputed journal hash does not match its manifest")

    recomputed_rows: dict[str, dict[str, Any]] = {}
    with recomputed_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            cid = str(row.get("config_id", ""))
            if cid in recomputed_rows:
                raise RuntimeError(f"Duplicate recomputed config_id {cid} at line {line_number}")
            validate_row(row, cid, expected[cid])
            recomputed_rows[cid] = row

    print(
        f"Coverage passed: expected={len(valid_ids)}; main={len(main_ids)}; "
        f"friend={len(friend_ids)}; overlap={len(overlap)}; union={len(main_ids | friend_ids)}; "
        f"local recomputations={len(recomputed_ids)}",
        flush=True,
    )

    temp_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    main_overlap: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    compared = discrepant_configs = 0
    max_numeric_delta = 0.0
    discrepant_fields: Counter[str] = Counter()
    discrepant_methods: Counter[str] = Counter()
    ranking_metric_differences: Counter[str] = Counter()
    method_max_delta: dict[str, float] = {}
    discrepancy_examples = []
    overrides_by_method: Counter[str] = Counter()
    try:
        with temp_path.open("wb") as out:
            for source_name, source_path, source_ids in (
                ("main", main_path, main_ids), ("friend", friend_path, friend_ids),
            ):
                with source_path.open("rb") as stream:
                    for line_number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        found = ID_PATTERN.findall(line)
                        if len(found) != 1:
                            raise ValueError(f"Invalid config_id at {source_path}:{line_number}")
                        cid = found[0].decode("ascii")
                        row = json.loads(line)
                        validate_row(row, cid, expected[cid])
                        if source_name == "main":
                            if cid in seen:
                                raise RuntimeError(f"Duplicate config_id in main journal: {cid}")
                            seen.add(cid)
                            if cid in friend_ids:
                                main_overlap[cid] = row
                            out.write(line)
                        elif cid in seen:
                            if cid not in main_overlap:
                                raise RuntimeError(f"Unexpected duplicate config_id during merge: {cid}")
                            mismatches, delta = compare_values(main_overlap[cid], row)
                            compared += 1
                            max_numeric_delta = max(max_numeric_delta, delta)
                            method_name = str(row.get("method", "unknown"))
                            if mismatches and method_name not in VERSION_SENSITIVE_METHODS:
                                raise RuntimeError(
                                    f"Unexpected cross-machine discrepancy for stable method {method_name}: {cid}"
                                )
                            method_max_delta[method_name] = max(method_max_delta.get(method_name, 0.0), delta)
                            if mismatches:
                                discrepant_configs += 1
                                discrepant_methods[method_name] += 1
                                for metric_name in ("val_accuracy_mean", "val_kappa_mean", "val_auc_macro_mean", "val_f1_macro_mean"):
                                    metric_mismatches, _ = compare_values(
                                        main_overlap[cid].get(metric_name), row.get(metric_name), metric_name,
                                    )
                                    if metric_mismatches:
                                        ranking_metric_differences[method_name + ":" + metric_name] += 1
                                samples = difference_samples(main_overlap[cid], row)
                                for field, _, _ in samples:
                                    discrepant_fields[field.lstrip(".").split(".")[0]] += 1
                                if len(discrepancy_examples) < 5:
                                    discrepancy_examples.append({
                                        "config_id": cid,
                                        "members": row.get("members"),
                                        "method": row.get("method"),
                                        "differences": [
                                            {"field": field, "main": left, "friend": right}
                                            for field, left, right in samples[:8]
                                        ],
                                    })
                        else:
                            seen.add(cid)
                            method_name = str(row.get("method", "unknown"))
                            if method_name in VERSION_SENSITIVE_METHODS:
                                replacement = recomputed_rows[cid]
                                out.write((json.dumps(
                                    replacement, ensure_ascii=False, separators=(",", ":"),
                                ) + "\n").encode("utf-8"))
                                overrides_by_method[method_name] += 1
                            else:
                                out.write(line)
            out.flush()
            os.fsync(out.fileno())
        if len(seen) != len(valid_ids):
            raise RuntimeError(f"Merged journal has {len(seen)} unique IDs; expected {len(valid_ids)}")
        if discrepant_configs:
            print(f"Discrepant field roots: {dict(discrepant_fields)}", flush=True)
            print(f"Discrepant configs by method: {dict(discrepant_methods)}", flush=True)
            print(f"Top-level ranking metric differences: {dict(ranking_metric_differences)}", flush=True)
            print(f"Maximum numeric delta by method: {method_max_delta}", flush=True)
            for example in discrepancy_examples:
                print("DISCREPANCY " + json.dumps(example, ensure_ascii=False), flush=True)
        os.replace(temp_path, output_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    manifest = {
        "canonical_config_count": len(valid_ids),
        "merged_unique_config_count": len(seen),
        "main_source": str(main_path), "main_source_sha256": file_sha256(main_path),
        "main_rows": main_stats["rows"], "main_unique_config_ids": len(main_ids),
        "friend_source": str(friend_path), "friend_source_sha256": file_sha256(friend_path),
        "friend_rows": friend_stats["rows"], "friend_unique_config_ids": len(friend_ids),
        "recomputed_source": str(recomputed_path),
        "recomputed_source_sha256": file_sha256(recomputed_path),
        "recomputed_rows": recomputed_stats["rows"],
        "recomputed_unique_config_ids": len(recomputed_ids),
        "friend_only_sensitive_overrides_by_method": dict(overrides_by_method),
        "cross_machine_discrepancies_allowed_for_methods": sorted(VERSION_SENSITIVE_METHODS),
        "overlap_config_ids": len(overlap), "duplicate_rows_removed": len(overlap),
        "overlap_metric_rows_compared": compared,
        "overlap_discrepant_configs": discrepant_configs,
        "overlap_max_numeric_delta": max_numeric_delta,
        "main_internal_duplicate_rows": main_stats["duplicate_rows"],
        "friend_internal_duplicate_rows": friend_stats["duplicate_rows"],
        "test_metrics_used_for_merge_or_selection": False,
        "merged_output": str(output_path), "merged_output_sha256": file_sha256(output_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Merged {len(seen)} unique configs; removed {len(overlap)} overlap rows; "
        f"compared {compared} duplicate rows; allowed version-sensitive differences={discrepant_configs}; "
        f"friend-only overrides={dict(overrides_by_method)}; largest metric delta={max_numeric_delta}; "
        f"output={output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
