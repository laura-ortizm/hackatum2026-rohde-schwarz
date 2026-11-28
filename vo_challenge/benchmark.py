"""Run the stereo VO pipeline over several sequences and summarize the metrics.

Example:
    python vo_challenge/benchmark.py --data-dir /path/to/dataset_extracted --run-name baseline_main
    python vo_challenge/benchmark.py --run-name stereo_boost_v1 --compare baseline_main
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR

COLUMNS = (
    ("seq", "seq", "{}"),
    ("position_rmse_mm", "rmse_mm", "{:.1f}"),
    ("orientation_mean_deg", "ori_deg", "{:.2f}"),
    ("failed_steps", "failed", "{:d}"),
    ("median_inliers", "med_inl", "{:.0f}"),
    ("median_reprojection_error_px", "reproj_px", "{:.3f}"),
    ("processing_seconds", "time_s", "{:.1f}"),
)


def sequence_names(first: int, last: int) -> list[str]:
    return [f"seq{index:02d}" for index in range(first, last + 1)]


def run_sequence(
    sequence: str,
    data_dir: Path,
    output_dir: Path,
    max_frames: int | None,
    overrides: dict[str, str],
    no_imu: bool,
) -> str:
    # Imported here so each worker process loads OpenCV on its own.
    import main as pipeline

    args = argparse.Namespace(
        sequence=sequence,
        data_dir=data_dir,
        output_dir=output_dir,
        max_frames=max_frames,
        debug=False,
        log_every=0,
        no_gui=True,
        no_imu=no_imu,
        config_overrides=overrides,
    )
    pipeline.run(args)
    return sequence


def load_row(run_dir: Path, sequence: str) -> dict | None:
    path = run_dir / sequence / "metrics.json"
    if not path.is_file():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    evaluation = metrics.get("evaluation") or {}
    rmse = evaluation.get("position_rmse_m")
    return {
        "seq": sequence,
        "position_rmse_mm": None if rmse is None else 1000.0 * rmse,
        "orientation_mean_deg": evaluation.get("orientation_mean_deg"),
        "failed_steps": metrics.get("failed_steps"),
        "median_inliers": metrics.get("median_inliers"),
        "median_reprojection_error_px": metrics.get("median_reprojection_error_px"),
        "processing_seconds": metrics.get("processing_seconds"),
    }


def format_value(template: str, value) -> str:
    if value is None:
        return "-"
    if template == "{:d}":
        return template.format(int(value))
    return template.format(value)


def aggregate(rows: list[dict], reducer) -> dict:
    summary = {}
    for key, _, _ in COLUMNS[1:]:
        values = [row[key] for row in rows if row.get(key) is not None]
        summary[key] = float(reducer(values)) if values else None
    return summary


def print_table(rows: list[dict]) -> None:
    widths = [max(9, len(header)) for _, header, _ in COLUMNS]
    print("  ".join(header.rjust(width) for (_, header, _), width in zip(COLUMNS, widths)))
    print("  ".join("-" * width for width in widths))

    def emit(label: str, row: dict) -> None:
        cells = [label]
        for key, _, template in COLUMNS[1:]:
            value = row.get(key)
            if template == "{:d}" and value is not None and not float(value).is_integer():
                template = "{:.1f}"
            cells.append(format_value(template, value))
        print("  ".join(cell.rjust(width) for cell, width in zip(cells, widths)))

    for row in rows:
        emit(row["seq"], row)
    print("  ".join("-" * width for width in widths))
    emit("mean", aggregate(rows, np.mean))
    emit("median", aggregate(rows, np.median))


def print_comparison(rows: list[dict], reference_rows: list[dict], name: str, reference_name: str) -> None:
    reference = {row["seq"]: row for row in reference_rows}
    pairs = [(row, reference[row["seq"]]) for row in rows if row["seq"] in reference]
    if not pairs:
        print(f"No sequences in common with {reference_name}.")
        return
    header = (
        f"{'seq':>6}  {reference_name + ' mm':>20}  {name + ' mm':>20}  {'delta %':>8}  "
        f"{reference_name + ' deg':>20}  {name + ' deg':>20}"
    )
    print(header)
    print("-" * len(header))

    def cell(value, template):
        return "-" if value is None else template.format(value)

    def delta(new, old):
        if new is None or old is None or old == 0:
            return "-"
        return f"{100.0 * (new - old) / old:+.1f}"

    for row, old in pairs:
        print(
            f"{row['seq']:>6}  {cell(old['position_rmse_mm'], '{:.1f}'):>20}  "
            f"{cell(row['position_rmse_mm'], '{:.1f}'):>20}  "
            f"{delta(row['position_rmse_mm'], old['position_rmse_mm']):>8}  "
            f"{cell(old['orientation_mean_deg'], '{:.2f}'):>20}  "
            f"{cell(row['orientation_mean_deg'], '{:.2f}'):>20}"
        )
    print("-" * len(header))
    for label, reducer in (("mean", np.mean), ("median", np.median)):
        new = aggregate([row for row, _ in pairs], reducer)
        old = aggregate([old for _, old in pairs], reducer)
        print(
            f"{label:>6}  {cell(old['position_rmse_mm'], '{:.1f}'):>20}  "
            f"{cell(new['position_rmse_mm'], '{:.1f}'):>20}  "
            f"{delta(new['position_rmse_mm'], old['position_rmse_mm']):>8}  "
            f"{cell(old['orientation_mean_deg'], '{:.2f}'):>20}  "
            f"{cell(new['orientation_mean_deg'], '{:.2f}'):>20}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark stereo VO over sequences with ground truth.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory containing seq01–seq20.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_DIR, help="Root for run folders.")
    parser.add_argument("--run-name", default="benchmark", help="Results go to <output-root>/<run-name>/<seq>.")
    parser.add_argument("--first", type=int, default=1, help="First sequence number.")
    parser.add_argument("--last", type=int, default=10, help="Last sequence number.")
    parser.add_argument("--max-frames", type=int, help="Process only the first N pairs of each sequence.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="Parallel sequence workers.")
    parser.add_argument("--summary-only", action="store_true", help="Print tables from existing results.")
    parser.add_argument("--compare", help="Name of a previous run to compare against.")
    parser.add_argument("--no-imu", action="store_true", help="Ignore the gyroscope.")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="Override a StereoVOConfig field (repeatable).",
    )
    args = parser.parse_args()
    if not 1 <= args.first <= args.last <= 20:
        parser.error("Sequence range must satisfy 1 <= first <= last <= 20.")
    from main import parse_overrides

    try:
        overrides = parse_overrides(args.overrides)
    except ValueError as error:
        parser.error(str(error))

    sequences = sequence_names(args.first, args.last)
    data_dir = args.data_dir.expanduser().resolve()
    run_dir = (args.output_root.expanduser() / args.run_name).resolve()

    if not args.summary_only:
        run_dir.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        workers = max(1, min(args.workers, len(sequences)))
        print(f"Running {len(sequences)} sequences with {workers} workers into {run_dir}", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    run_sequence, sequence, data_dir, run_dir, args.max_frames, overrides, args.no_imu
                ): sequence
                for sequence in sequences
            }
            for future in as_completed(futures):
                sequence = futures[future]
                try:
                    future.result()
                    print(f"  done {sequence} ({perf_counter() - started:.1f} s elapsed)", flush=True)
                except Exception as error:  # Keep the remaining sequences running.
                    print(f"  FAILED {sequence}: {error}", flush=True)
        print(f"Wall time: {perf_counter() - started:.1f} s\n", flush=True)

    rows = [row for sequence in sequences if (row := load_row(run_dir, sequence)) is not None]
    if not rows:
        parser.exit(1, f"No metrics found in {run_dir}\n")
    print(f"Run: {args.run_name}")
    print_table(rows)
    (run_dir / "summary.json").write_text(
        json.dumps({"rows": rows, "mean": aggregate(rows, np.mean), "median": aggregate(rows, np.median)}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    if args.compare:
        reference_dir = (args.output_root.expanduser() / args.compare).resolve()
        reference_rows = [row for sequence in sequences if (row := load_row(reference_dir, sequence)) is not None]
        print()
        print_comparison(rows, reference_rows, args.run_name, args.compare)


if __name__ == "__main__":
    main()
