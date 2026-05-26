#!/usr/bin/env python3
"""
cuDF smoke test.

Usage:
    python test_cudf_smoke.py
    python test_cudf_smoke.py --rows 5000000

This script checks:
  1. nvidia-smi availability
  2. cudf import and version
  3. basic cudf.DataFrame operations
  4. pandas equivalence for groupby
  5. cudf.read_csv
  6. large-ish groupby workload
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


def print_header(title: str) -> None:
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def run_step(name: str, func: Callable[[], None]) -> bool:
    print(f"[RUN ] {name}")
    try:
        func()
    except Exception as e:
        print(f"[FAIL] {name}")
        print(f"       {type(e).__name__}: {e}")
        return False
    else:
        print(f"[PASS] {name}")
        return True


def check_nvidia_smi() -> None:
    result = subprocess.run(
        ["nvidia-smi"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "nvidia-smi failed. NVIDIA driver or GPU visibility may be broken.\n"
            + result.stderr
        )

    lines = result.stdout.splitlines()
    for line in lines[:15]:
        print(line)


def import_cudf():
    import cudf  # type: ignore

    print(f"cuDF version: {cudf.__version__}")
    return cudf


def test_basic_dataframe(cudf) -> None:
    df = cudf.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "y": [10, 20, 30, 40, 50],
        }
    )

    df["z"] = df["x"] * df["y"]

    total = int(df["z"].sum())

    print(df)
    print(f"sum(z) = {total}")

    assert total == 550


def test_pandas_equivalence(cudf) -> None:
    pdf = pd.DataFrame(
        {
            "key": ["a", "b", "a", "c", "b", "a"],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [10, 20, 30, 40, 50, 60],
        }
    )

    gdf = cudf.from_pandas(pdf)

    expected = (
        pdf.assign(z=pdf["x"] * pdf["y"] + pdf["x"] ** 2)
        .groupby("key")["z"]
        .sum()
        .sort_index()
    )

    actual = (
        gdf.assign(z=gdf["x"] * gdf["y"] + gdf["x"] ** 2)
        .groupby("key")["z"]
        .sum()
        .sort_index()
        .to_pandas()
    )

    print("pandas result:")
    print(expected)
    print()
    print("cuDF result:")
    print(actual)

    pd.testing.assert_series_equal(
        expected,
        actual,
        check_dtype=False,
        check_names=False,
    )


def test_csv_io(cudf) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "cudf_test.csv"

        pdf = pd.DataFrame(
            {
                "id": range(10),
                "group": ["a", "b"] * 5,
                "value": [i * 0.5 for i in range(10)],
            }
        )

        pdf.to_csv(path, index=False)

        gdf = cudf.read_csv(path)

        print(gdf)

        assert len(gdf) == 10
        assert list(gdf.columns) == ["id", "group", "value"]

        result = gdf.groupby("group")["value"].sum().sort_index().to_pandas()

        expected = pdf.groupby("group")["value"].sum().sort_index()

        pd.testing.assert_series_equal(
            expected,
            result,
            check_dtype=False,
            check_names=False,
        )


def test_large_groupby(cudf, rows: int) -> None:
    rng = np.random.default_rng(0)

    print(f"Generating test data: rows={rows:,}")

    key = rng.integers(0, 1000, size=rows, dtype=np.int32)
    x = rng.normal(size=rows).astype(np.float64)
    y = rng.normal(size=rows).astype(np.float64)

    t0 = time.perf_counter()

    df = cudf.DataFrame(
        {
            "key": key,
            "x": x,
            "y": y,
        }
    )

    df["z"] = df["x"] * df["y"] + df["x"] ** 2

    result = df.groupby("key")["z"].mean().sort_index()

    # Force materialization back to host so lazy/asynchronous work is completed.
    result_pd = result.to_pandas()

    t1 = time.perf_counter()

    print(result.head())
    print(f"number of groups: {len(result_pd)}")
    print(f"elapsed: {t1 - t0:.3f} sec")

    assert 1 <= len(result_pd) <= 1000
    assert np.isfinite(result_pd.to_numpy()).all()


def check_nvidia_smi_after() -> None:
    result = subprocess.run(
        ["nvidia-smi"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    lines = result.stdout.splitlines()
    for line in lines[:15]:
        print(line)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a basic cuDF smoke test.")
    parser.add_argument(
        "--rows",
        type=int,
        default=1_000_000,
        help="Number of rows for the large groupby test. Default: 1,000,000",
    )

    args = parser.parse_args()

    print_header("cuDF smoke test")

    results: list[bool] = []

    results.append(run_step("nvidia-smi before test", check_nvidia_smi))

    cudf_holder = {}

    def step_import_cudf() -> None:
        cudf_holder["cudf"] = import_cudf()

    results.append(run_step("import cudf", step_import_cudf))

    if "cudf" not in cudf_holder:
        print()
        print("cuDF could not be imported. Aborting remaining tests.")
        return 1

    cudf = cudf_holder["cudf"]

    results.append(run_step("basic DataFrame operation", lambda: test_basic_dataframe(cudf)))
    results.append(run_step("pandas equivalence", lambda: test_pandas_equivalence(cudf)))
    results.append(run_step("CSV IO", lambda: test_csv_io(cudf)))
    results.append(run_step("large groupby", lambda: test_large_groupby(cudf, args.rows)))
    results.append(run_step("nvidia-smi after test", check_nvidia_smi_after))

    print_header("summary")

    passed = sum(results)
    total = len(results)

    print(f"passed: {passed}/{total}")

    if all(results):
        print("RESULT: OK - cuDF appears to be working.")
        return 0
    else:
        print("RESULT: NG - at least one cuDF check failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
