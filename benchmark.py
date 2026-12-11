"""
benchmark.py — Automated threshold benchmarking & evaluation for ClipMatch.

Sweeps coarse and fine NCC thresholds across a test set of query clips
and exports a CSV report to determine the optimal threshold configuration
for maximum accuracy and F1-score.

Usage:
  python benchmark.py [--queries-dir PATH] [--method {diagonal,standard}]
                      [--tolerance-sec SECONDS] [--ground-truth-csv PATH]
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import logging
import re
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    COARSE_FPS,
    DB_VIDEOS_DIR,
    ENABLE_MIRROR_MATCHING,
    ENABLE_PATCH_EARLY_REJECTION,
    FINE_FPS,
    NCC_COARSE_THRESHOLD,
    NCC_FINE_THRESHOLD,
    PATCH_GRID_SIZE,
    PATCH_MIN_PASS_RATIO,
    PATCH_SCORE_THRESHOLD,
    WINDOW_PADDING_SEC,
    video_sort_key,
)
from services.frame_extractor import (
    extract_frames_at_fps,
    extract_stored_frames_at_fps,
    extract_stored_frames_from_db,
    get_video_duration_sec,
)
from services.matcher import _fine_search
from services.ncc import sliding_window_ncc_oriented

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark")

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


@dataclass
class QueryBenchmarkResult:
    """Raw matching profile for a single query clip."""
    query_name: str
    is_positive: bool | None
    true_video_id: str | None
    true_start_sec: float | None
    true_end_sec: float | None
    query_duration_sec: float
    pred_video_id: str
    pred_coarse_score: float
    pred_fine_score: float
    pred_timestamp_sec: float
    pred_orientation: str
    elapsed_sec: float
    peak_traced_mb: float = 0.0
    peak_rss_mb: float = 0.0


def _get_process_peak_rss_mb() -> float:
    """Return peak process resident set size in MiB when supported by OS."""
    if sys.platform == "win32":
        import ctypes.wintypes as wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
        return 0.0

    try:
        import resource

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        return maxrss / divisor
    except Exception:  # noqa: BLE001
        return 0.0


def parse_ground_truth_from_name(
    filename: str | Path, available_db_videos: list[str]
) -> tuple[bool | None, str | None, float | None, float | None]:
    """
    Extract expected polarity, video ID, and explicit timestamps when present.

    Supports both legacy names (e.g. ``query_video7(0_56-1_11).mp4``) and
    dataset names (e.g. ``positive1_Video_01_0-35-0.mp4``, ``negative_1.mp4``).
    Ambiguous timestamp suffixes are left as ``None`` rather than guessed.
    """
    path = Path(filename)
    stem = path.stem
    parent_names = {part.lower() for part in path.parts[:-1]}

    if "negative" in parent_names or stem.lower().startswith("negative"):
        return False, None, None, None

    # 1. Parse explicit parenthesized timestamps: (MM_SS-MM_SS) or (SS-SS)
    start_sec: float | None = None
    end_sec: float | None = None

    time_match_colon = re.search(r"\((\d+)[_:.](\d+)\s*-\s*(\d+)[_:.](\d+)\)", stem)
    if time_match_colon:
        m1, s1, m2, s2 = map(int, time_match_colon.groups())
        start_sec = float(m1 * 60 + s1)
        end_sec = float(m2 * 60 + s2)
    else:
        time_match_sec = re.search(r"\((\d+)\s*-\s*(\d+)\)", stem)
        if time_match_sec:
            start_sec = float(time_match_sec.group(1))
            end_sec = float(time_match_sec.group(2))

    # 2. Match against known database video IDs (longest match first, no trailing digit overlap)
    matched_video_id: str | None = None
    for db_vid in sorted(available_db_videos, key=len, reverse=True):
        if re.search(rf"(?i){re.escape(db_vid)}(?!\d)", stem):
            matched_video_id = db_vid
            break

    if matched_video_id is None:
        base_name = re.sub(r"\(.*?\)", "", stem).strip()
        clean_base = re.sub(r"[^a-zA-Z0-9]", "", base_name).lower()
        for db_vid in sorted(available_db_videos, key=len, reverse=True):
            clean_db = re.sub(r"[^a-zA-Z0-9]", "", db_vid).lower()
            if clean_base == clean_db or clean_base.endswith(clean_db):
                matched_video_id = db_vid
                break

    is_positive: bool | None = None
    if matched_video_id is not None or "positive" in parent_names or stem.lower().startswith("positive"):
        is_positive = True

    return is_positive, matched_video_id, start_sec, end_sec


def load_ground_truth_csv(
    csv_path: Path,
) -> dict[str, tuple[bool | None, str | None, float | None, float | None]]:
    """
    Load ground truth annotations from a CSV file.
    Expected headers: query_filename, [is_positive], true_video_id, [true_start_sec, true_end_sec]
    """
    mapping: dict[str, tuple[bool | None, str | None, float | None, float | None]] = {}
    if not csv_path.exists():
        return mapping

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = (row.get("query_filename") or "").strip()
            vid = (row.get("true_video_id") or "").strip() or None
            start = float(row["true_start_sec"]) if row.get("true_start_sec") else None
            end = float(row["true_end_sec"]) if row.get("true_end_sec") else None
            raw_pos = (row.get("is_positive") or "").strip().lower()
            if raw_pos in {"1", "true", "yes", "positive"}:
                is_pos: bool | None = True
            elif raw_pos in {"0", "false", "no", "negative"}:
                is_pos = False
            elif vid and vid.upper() not in {"NONE", "NEGATIVE"}:
                is_pos = True
            elif vid and vid.upper() in {"NONE", "NEGATIVE"}:
                is_pos = False
                vid = None
            else:
                is_pos = None
            if fname:
                mapping[fname] = (is_pos, vid, start, end)

    return mapping


def discover_query_files(queries_dir: Path, limit_per_class: int | None = None) -> list[Path]:
    """Discover query videos recursively, optionally capping positive/negative counts."""
    all_files = [
        f
        for f in sorted(queries_dir.rglob("*"), key=lambda p: video_sort_key(p.name))
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if limit_per_class is None or limit_per_class <= 0:
        return all_files

    selected: list[Path] = []
    counts: dict[str, int] = {}
    for path in all_files:
        bucket = path.parent.name.lower() if path.parent != queries_dir else "root"
        if counts.get(bucket, 0) < limit_per_class:
            selected.append(path)
            counts[bucket] = counts.get(bucket, 0) + 1
    return selected


def summarize_dataset(db_video_paths: dict[str, Path]) -> tuple[int, float]:
    """Return (video_count, total_duration_sec) across discovered DB videos."""
    total_duration = 0.0
    for path in db_video_paths.values():
        try:
            total_duration += get_video_duration_sec(path)
        except IOError:
            continue
    return len(db_video_paths), round(total_duration, 2)


def evaluate_query(
    query_path: Path,
    db_video_paths: dict[str, Path],
    method: str = "diagonal",
) -> tuple[str, float, float, float, str, float, float, float, float]:
    """
    Run one full matching pass over all DB videos to find the unconditional
    best candidate video, coarse score, fine score, timestamp, duration, and memory.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    start_time = time.time()

    try:
        query_frames_coarse = extract_frames_at_fps(query_path, COARSE_FPS)
        if not query_frames_coarse:
            _, peak_bytes = tracemalloc.get_traced_memory()
            return "", 0.0, 0.0, 0.0, "normal", 0.0, time.time() - start_time, peak_bytes / (1024 * 1024), _get_process_peak_rss_mb()

        query_frames_only = [f for f, _ in query_frames_coarse]
        n_query = len(query_frames_only)
        try:
            query_duration_sec = get_video_duration_sec(query_path)
        except IOError:
            query_duration_sec = n_query / COARSE_FPS

        # Coarse search across all DB videos (aligned with production oriented scoring)
        best_per_video: dict[str, tuple[float, float, list[tuple[float, float]]]] = {}

        for video_id, video_path in db_video_paths.items():
            try:
                db_frames = extract_stored_frames_from_db(video_id, COARSE_FPS)
            except Exception:
                try:
                    db_frames = extract_stored_frames_at_fps(video_id, video_path, COARSE_FPS)
                except Exception:
                    try:
                        db_frames = extract_frames_at_fps(video_path, COARSE_FPS)
                    except Exception:
                        continue

            if len(db_frames) < n_query:
                continue

            scored_oriented = sliding_window_ncc_oriented(
                query_frames_only,
                db_frames,
                step=1,
                method=method,
                mirror_matching=ENABLE_MIRROR_MATCHING,
                enable_patch_early_rejection=ENABLE_PATCH_EARLY_REJECTION,
                patch_grid_size=PATCH_GRID_SIZE,
                patch_score_threshold=PATCH_SCORE_THRESHOLD,
                patch_min_pass_ratio=PATCH_MIN_PASS_RATIO,
            )
            scored = [(s, t) for s, t, _ in scored_oriented]
            if scored:
                best_score, best_ts = max(scored, key=lambda x: x[0])
                best_per_video[video_id] = (best_score, best_ts, scored)

        if not best_per_video:
            _, peak_bytes = tracemalloc.get_traced_memory()
            return "", 0.0, 0.0, 0.0, "normal", query_duration_sec, time.time() - start_time, peak_bytes / (1024 * 1024), _get_process_peak_rss_mb()

        ranked_candidates = sorted(best_per_video.items(), key=lambda x: x[1][0], reverse=True)
        query_frames_fine = extract_frames_at_fps(query_path, FINE_FPS)

        best_candidate_vid = ""
        best_coarse_score = 0.0
        best_fine_score = 0.0
        best_fine_ts = 0.0
        best_orientation = "normal"

        for video_id, (coarse_score, _best_ts, scored) in ranked_candidates[:3]:
            video_path = db_video_paths[video_id]
            top_windows = sorted(scored, key=lambda x: x[0], reverse=True)[:5]
            candidate_windows = [(s, t) for s, t in top_windows]

            fine_result = _fine_search(
                query_clip_path=query_path,
                video_path=video_path,
                candidate_windows=candidate_windows,
                query_duration_sec=query_duration_sec,
                window_padding_sec=WINDOW_PADDING_SEC,
                method=method,
                query_frames_fine=query_frames_fine,
                mirror_matching=ENABLE_MIRROR_MATCHING,
                enable_patch_early_rejection=False,
                fine_threshold=0.0,
            )

            if fine_result and fine_result[0] > best_fine_score:
                best_fine_score = fine_result[0]
                best_fine_ts = fine_result[1]
                best_orientation = fine_result[2]
                best_candidate_vid = video_id
                best_coarse_score = coarse_score

        elapsed = time.time() - start_time
        _, peak_bytes = tracemalloc.get_traced_memory()
        return (
            best_candidate_vid,
            best_coarse_score,
            best_fine_score,
            best_fine_ts,
            best_orientation,
            round(query_duration_sec, 2),
            elapsed,
            round(peak_bytes / (1024 * 1024), 2),
            round(_get_process_peak_rss_mb(), 2),
        )
    finally:
        if not was_tracing:
            tracemalloc.stop()


def score_threshold_pair(
    query_results: list[QueryBenchmarkResult],
    coarse_th: float,
    fine_th: float,
    tolerance_sec: float,
) -> dict[str, Any]:
    """Compute TP/TN/FP/FN and classification metrics for one threshold pair."""
    tp = fp = tn = fn = 0
    ts_checked = 0
    ts_matched = 0

    for q in query_results:
        if q.is_positive is None:
            continue

        matched = (q.pred_coarse_score >= coarse_th) and (q.pred_fine_score >= fine_th)
        if q.is_positive:
            if not matched:
                fn += 1
                continue

            vid_correct = bool(q.true_video_id) and (
                q.pred_video_id.lower() == q.true_video_id.lower()
            )
            ts_correct = True
            if q.true_start_sec is not None:
                ts_checked += 1
                ts_correct = abs(q.pred_timestamp_sec - q.true_start_sec) <= tolerance_sec
                if vid_correct and ts_correct:
                    ts_matched += 1

            if vid_correct and ts_correct:
                tp += 1
            else:
                fp += 1
        else:
            if matched:
                fp += 1
            else:
                tn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total * 100.0 if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_score = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "coarse_threshold": round(float(coarse_th), 2),
        "fine_threshold": round(float(fine_th), 2),
        "total_queries": total,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "accuracy_pct": round(accuracy, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1_score, 4),
        "timestamp_labelled_queries": ts_checked,
        "timestamp_hits": ts_matched,
    }


def run_benchmark(
    queries_dir: Path,
    db_videos_dir: Path,
    ground_truth_csv_path: Path | None = None,
    method: str = "diagonal",
    tolerance_sec: float = 3.0,
    output_sweep_csv: Path = Path("threshold_benchmark.csv"),
    output_details_csv: Path = Path("benchmark_query_details.csv"),
    limit_per_class: int | None = None,
    use_configured_thresholds: bool = False,
    output_summary_json: Path | None = None,
) -> dict[str, Any] | None:
    print("=" * 65)
    print("  ClipMatch — Threshold Evaluation & Optimization Engine")
    print("=" * 65)
    print(f"  Queries Directory : {queries_dir.resolve()}")
    print(f"  DB Directory      : {db_videos_dir.resolve()}")
    print(f"  Matching Method   : {method.upper()}")
    print(f"  Timestamp Error   : ±{tolerance_sec:.1f}s")
    print(f"  Output Sweep CSV  : {output_sweep_csv.name}")
    print(f"  Output Details CSV: {output_details_csv.name}")
    print("=" * 65)

    if not queries_dir.exists():
        queries_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[INFO] Created queries folder: {queries_dir.resolve()}")
        print("Please place your test query clips in this directory and re-run.")
        return None

    # Discover DB videos
    db_video_paths: dict[str, Path] = {}
    for f in sorted(db_videos_dir.iterdir(), key=video_sort_key):
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
            db_video_paths[f.stem] = f

    if not db_video_paths:
        print(f"\n[ERROR] No database videos found in {db_videos_dir.resolve()}")
        return None

    dataset_videos, dataset_duration_sec = summarize_dataset(db_video_paths)
    print(f"\n[OK] Found {dataset_videos} DB videos ({dataset_duration_sec:.1f}s total).")

    # Discover Query files recursively
    query_files = discover_query_files(queries_dir, limit_per_class=limit_per_class)

    if not query_files:
        print(f"\n[ERROR] No query video files found in '{queries_dir.resolve()}'.")
        return None

    print(f"[OK] Found {len(query_files)} test query clips.\n")

    gt_map = load_ground_truth_csv(ground_truth_csv_path) if ground_truth_csv_path else {}
    available_vids = list(db_video_paths.keys())

    query_results: list[QueryBenchmarkResult] = []

    print("Phase 1: Evaluating Raw Match Scores Across All Queries...")
    print("-" * 65)

    for idx, qpath in enumerate(query_files, 1):
        rel_name = str(qpath.relative_to(queries_dir))
        if rel_name in gt_map:
            is_pos, true_vid, true_start, true_end = gt_map[rel_name]
        elif qpath.name in gt_map:
            is_pos, true_vid, true_start, true_end = gt_map[qpath.name]
        else:
            is_pos, true_vid, true_start, true_end = parse_ground_truth_from_name(qpath, available_vids)

        label_desc = "NEGATIVE" if is_pos is False else (true_vid or "Unknown")
        ts_info = f" @ {true_start:.1f}s" if true_start is not None else ""
        print(f"[{idx}/{len(query_files)}] Processing: {rel_name}")
        print(f"      Ground Truth : {label_desc}{ts_info}")

        (
            pred_vid,
            coarse_score,
            fine_score,
            pred_ts,
            orientation,
            query_dur,
            elapsed,
            peak_traced_mb,
            peak_rss_mb,
        ) = evaluate_query(qpath, db_video_paths, method=method)

        print(
            f"      Match Output : {pred_vid or 'NO_CANDIDATE'} (Coarse={coarse_score:.4f}, "
            f"Fine={fine_score:.4f} @ {pred_ts:.1f}s) [{elapsed:.1f}s, {peak_rss_mb:.1f} MB RSS]"
        )

        query_results.append(
            QueryBenchmarkResult(
                query_name=rel_name,
                is_positive=is_pos,
                true_video_id=true_vid,
                true_start_sec=true_start,
                true_end_sec=true_end,
                query_duration_sec=query_dur,
                pred_video_id=pred_vid,
                pred_coarse_score=coarse_score,
                pred_fine_score=fine_score,
                pred_timestamp_sec=pred_ts,
                pred_orientation=orientation,
                elapsed_sec=elapsed,
                peak_traced_mb=peak_traced_mb,
                peak_rss_mb=peak_rss_mb,
            )
        )

    # ── Export Query Details CSV ──────────────────────────────────────────────
    with open(output_details_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "query_file",
            "expected_match",
            "true_video_id",
            "true_start_sec",
            "true_end_sec",
            "query_duration_sec",
            "dataset_videos",
            "dataset_duration_sec",
            "match_result",
            "predicted_video_id",
            "predicted_timestamp_sec",
            "coarse_ncc_score",
            "fine_ncc_score",
            "orientation",
            "elapsed_seconds",
            "peak_traced_mb",
            "peak_rss_mb",
        ])
        for q in query_results:
            configured_hit = (
                q.pred_coarse_score >= NCC_COARSE_THRESHOLD
                and q.pred_fine_score >= NCC_FINE_THRESHOLD
            )
            expected_label = (
                "positive" if q.is_positive is True else ("negative" if q.is_positive is False else "unlabelled")
            )
            writer.writerow([
                q.query_name,
                expected_label,
                q.true_video_id or "",
                f"{q.true_start_sec:.2f}" if q.true_start_sec is not None else "",
                f"{q.true_end_sec:.2f}" if q.true_end_sec is not None else "",
                f"{q.query_duration_sec:.2f}",
                dataset_videos,
                f"{dataset_duration_sec:.2f}",
                "match_found" if configured_hit else "no_match",
                q.pred_video_id,
                f"{q.pred_timestamp_sec:.2f}",
                f"{q.pred_coarse_score:.4f}",
                f"{q.pred_fine_score:.4f}",
                q.pred_orientation,
                f"{q.elapsed_sec:.2f}",
                f"{q.peak_traced_mb:.2f}",
                f"{q.peak_rss_mb:.2f}",
            ])

    print(f"\n[OK] Saved individual query details to: {output_details_csv.resolve()}")

    # ── Phase 2: Configured Baseline & Threshold Sweep ────────────────────────
    print("\nPhase 2: Computing Baseline & Threshold Sweep Metrics...")
    print("-" * 65)

    configured_metrics = score_threshold_pair(
        query_results, NCC_COARSE_THRESHOLD, NCC_FINE_THRESHOLD, tolerance_sec
    )

    if use_configured_thresholds:
        sweep_results = [configured_metrics]
    else:
        coarse_thresholds = np.round(np.arange(0.40, 0.81, 0.05), 2)
        fine_thresholds = np.round(np.arange(0.50, 0.91, 0.05), 2)
        sweep_results = [
            row
            for c_th in coarse_thresholds
            for f_th in fine_thresholds
            if (row := score_threshold_pair(query_results, float(c_th), float(f_th), tolerance_sec))["total_queries"] > 0
        ]
        sweep_results.sort(key=lambda r: (r["f1_score"], r["accuracy_pct"]), reverse=True)

    with open(output_sweep_csv, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "coarse_threshold",
            "fine_threshold",
            "total_queries",
            "true_positives",
            "true_negatives",
            "false_positives",
            "false_negatives",
            "accuracy_pct",
            "precision",
            "recall",
            "specificity",
            "f1_score",
            "timestamp_labelled_queries",
            "timestamp_hits",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sweep_results)

    print(f"[OK] Saved threshold sweep analysis to: {output_sweep_csv.resolve()}")

    latencies = [q.elapsed_sec for q in query_results]
    summary = {
        "method": method,
        "dataset_videos": dataset_videos,
        "dataset_duration_sec": dataset_duration_sec,
        "evaluated_queries": len(query_results),
        "mean_elapsed_sec": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "p95_elapsed_sec": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "max_peak_traced_mb": round(max((q.peak_traced_mb for q in query_results), default=0.0), 2),
        "max_peak_rss_mb": round(max((q.peak_rss_mb for q in query_results), default=0.0), 2),
        "configured_baseline": configured_metrics,
        "best_sweep": sweep_results[0] if sweep_results else None,
    }

    if output_summary_json is not None:
        output_summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[OK] Saved summary JSON to: {output_summary_json.resolve()}")

    print("\n" + "=" * 88)
    print("  CONFIGURED BASELINE & TOP THRESHOLD CONFIGURATIONS")
    print("=" * 88)
    print(
        f"  Configured ({NCC_COARSE_THRESHOLD:.2f}/{NCC_FINE_THRESHOLD:.2f}): "
        f"Acc={configured_metrics['accuracy_pct']:.2f}% P={configured_metrics['precision']:.4f} "
        f"R={configured_metrics['recall']:.4f} Spec={configured_metrics['specificity']:.4f} "
        f"F1={configured_metrics['f1_score']:.4f} "
        f"(TP/TN/FP/FN={configured_metrics['true_positives']}/{configured_metrics['true_negatives']}/"
        f"{configured_metrics['false_positives']}/{configured_metrics['false_negatives']})"
    )
    print("-" * 88)
    print(
        f"  {'Coarse':<8} {'Fine':<8} {'Accuracy':<10} {'Precision':<10} "
        f"{'Recall':<9} {'Spec':<9} {'F1':<9} {'TP/TN/FP/FN'}"
    )
    print("-" * 88)

    for row in sweep_results[:5]:
        counts = (
            f"{row['true_positives']}/{row['true_negatives']}/"
            f"{row['false_positives']}/{row['false_negatives']}"
        )
        print(
            f"  {row['coarse_threshold']:<8.2f} {row['fine_threshold']:<8.2f} "
            f"{row['accuracy_pct']:>6.2f}%   {row['precision']:<10.4f} "
            f"{row['recall']:<9.4f} {row['specificity']:<9.4f} {row['f1_score']:<9.4f} {counts}"
        )

    print("=" * 88)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="ClipMatch automated threshold evaluation and benchmarking."
    )
    parser.add_argument(
        "--queries-dir",
        type=Path,
        default=Path("./test_queries"),
        help="Directory containing query clips (default: ./test_queries)",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DB_VIDEOS_DIR,
        help=f"Directory containing database videos (default: {DB_VIDEOS_DIR})",
    )
    parser.add_argument(
        "--ground-truth-csv",
        type=Path,
        default=None,
        help="Optional CSV specifying ground truth video and timestamps",
    )
    parser.add_argument(
        "--method",
        choices=["diagonal", "standard", "alternate"],
        default="diagonal",
        help="NCC matching method (default: diagonal)",
    )
    parser.add_argument(
        "--tolerance-sec",
        type=float,
        default=3.0,
        help="Allowed timestamp deviation in seconds for a hit (default: 3.0)",
    )
    parser.add_argument(
        "--output-sweep",
        type=Path,
        default=Path("threshold_benchmark.csv"),
        help="Output CSV for threshold sweep (default: threshold_benchmark.csv)",
    )
    parser.add_argument(
        "--output-details",
        type=Path,
        default=Path("benchmark_query_details.csv"),
        help="Output CSV for query raw results (default: benchmark_query_details.csv)",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=None,
        help="Optional cap per subfolder (e.g., 5 positive + 5 negative) for repeatable smoke runs",
    )
    parser.add_argument(
        "--use-configured-thresholds",
        action="store_true",
        default=False,
        help="Evaluate only the configured NCC thresholds instead of sweeping",
    )
    parser.add_argument(
        "--output-summary-json",
        type=Path,
        default=None,
        help="Optional output path for JSON benchmark summary",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        queries_dir=args.queries_dir,
        db_videos_dir=args.db_dir,
        ground_truth_csv_path=args.ground_truth_csv,
        method=args.method,
        tolerance_sec=args.tolerance_sec,
        output_sweep_csv=args.output_sweep,
        output_details_csv=args.output_details,
        limit_per_class=args.limit_per_class,
        use_configured_thresholds=args.use_configured_thresholds,
        output_summary_json=args.output_summary_json,
    )

