#!/usr/bin/env python3
"""cuML smoke test (single GPU).

Usage:
    python test_cuml_smoke.py
    python test_cuml_smoke.py --skip-large
    python test_cuml_smoke.py --rows 200000 --features 32
    python test_cuml_smoke.py --with-umap --check-deps

Checks GPU visibility, RAPIDS imports, device-array computation, clustering,
PCA, regression, classification, nearest neighbors, and a larger KMeans job.
Optional UMAP and pip dependency checks are available. No packages are installed
or modified by this script. Exit status: 0 for all selected checks passing, 1
for failure, 2 for invalid CLI arguments. Not a comprehensive correctness proof.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback
from typing import Callable

import numpy as np


def print_header(title: str) -> None:
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def run_step(name: str, func: Callable[[], None], *, sync=None,
             verbose: bool = False) -> bool:
    print(f"[RUN ] {name}", flush=True)
    t0 = time.perf_counter()
    try:
        func()
        if sync is not None:
            sync()
    except Exception as e:
        print(f"[FAIL] {name}")
        print(f"       {type(e).__name__}: {e}")
        if verbose:
            traceback.print_exc(file=sys.stdout)
        return False
    else:
        print(f"[PASS] {name} ({time.perf_counter() - t0:.3f} sec)", flush=True)
        return True


def require(condition: bool, message: str) -> None:
    # Unlike plain assert, this remains active with python -O.
    if not condition:
        raise AssertionError(message)


def check_nvidia_smi() -> None:
    result = subprocess.run(["nvidia-smi"], text=True, capture_output=True,
                            check=False, timeout=30)
    if result.returncode != 0:
        raise RuntimeError("nvidia-smi failed:\n" + result.stderr)
    for line in result.stdout.splitlines()[:15]:
        print(line)


def check_dependencies() -> None:
    result = subprocess.run([sys.executable, "-m", "pip", "check"],
                            text=True, capture_output=True, check=False, timeout=120)
    print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip())
    require(result.returncode == 0, "pip check detected environment-wide problems")


def import_rapids():
    import cudf
    import cupy as cp
    import cuml
    import rmm
    import sklearn

    for name, mod in [("cuDF", cudf), ("cuML", cuml), ("CuPy", cp),
                      ("RMM", rmm), ("NumPy", np), ("scikit-learn", sklearn)]:
        print(f"{name:13}: {mod.__version__}")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"Executable   : {sys.executable}")
    return cudf, cp


def host(cp, value, name: str) -> np.ndarray:
    """Require genuine device-array output, then materialize on the host."""
    require(isinstance(value, cp.ndarray),
            f"{name}: expected cupy.ndarray, got {type(value).__name__}")
    result = cp.asnumpy(value)
    require(np.isfinite(result).all(), f"{name}: non-finite values")
    return result


def test_cuda(cp) -> None:
    count = cp.cuda.runtime.getDeviceCount()
    require(count > 0, "No CUDA device is visible")
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    name = props["name"]
    if isinstance(name, bytes):
        name = name.decode(errors="replace")
    free, total = cp.cuda.runtime.memGetInfo()
    print(f"CUDA devices : {count}; selected: {device.id} ({name})")
    print(f"Driver API   : {cp.cuda.runtime.driverGetVersion()}")
    print(f"Runtime API  : {cp.cuda.runtime.runtimeGetVersion()}")
    print(f"GPU memory   : {free / 2**30:.2f} / {total / 2**30:.2f} GiB free")
    x = cp.arange(16, dtype=cp.float32).reshape(4, 4)
    actual = host(cp, x @ x.T, "GPU matrix product")
    ref = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.testing.assert_allclose(actual, ref @ ref.T, rtol=1e-6, atol=1e-6)


def check_partition(labels: np.ndarray, groups: np.ndarray) -> None:
    """Verify cluster membership without assuming any label numbering."""
    require(labels.shape == groups.shape, "Unexpected label shape")
    assigned = []
    for group in np.unique(groups):
        unique = np.unique(labels[groups == group])
        require(unique.size == 1 and unique[0] >= 0,
                f"Group {group} was split or marked as noise: {unique}")
        assigned.append(unique[0])
    require(len(set(assigned)) == len(assigned), "Distinct groups were merged")


def check_kmeans_inertia(X: np.ndarray, labels: np.ndarray,
                         centers: np.ndarray, actual: float, *,
                         scale_aware: bool) -> None:
    """Compare with a direct FP64 sum of squared residuals on the CPU.

    For the non-dyadic FP32 case, allow a small absolute error proportional
    to the input's squared norm. Some distance implementations subtract
    large, nearly equal terms. The allowance is a smoke-test heuristic,
    not a rigorous forward-error bound for every GPU implementation.
    """
    X64 = X.astype(np.float64)
    C64 = centers.astype(np.float64)
    require(np.isfinite(actual) and actual >= 0, "Invalid KMeans inertia")
    require(np.issubdtype(labels.dtype, np.integer), "Non-integer KMeans labels")
    require(bool(np.all((labels >= 0) & (labels < len(centers)))),
            "KMeans labels out of range")
    residuals = X64 - C64[labels]
    expected = float(np.sum(residuals ** 2))
    atol = 1e-8 if X.dtype == np.float64 else 1e-5
    if scale_aware:
        atol += 8 * np.finfo(X.dtype).eps * float(np.sum(X64 ** 2))
    print(f"Inertia: GPU={actual:.9g}; CPU={expected:.9g}; "
          f"abs_error={abs(actual - expected):.3g}; atol={atol:.3g}")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def test_kmeans(cp) -> None:
    from cuml.cluster import KMeans

    # Preserve the original FP32 case, add a binary-exact FP32 case with a
    # tight inertia check, and repeat the original case in double precision.
    original = [[0, 0], [.1, .2], [.2, .1],
                [9, 9], [9.1, 9.2], [9.2, 9.1]]
    dyadic = [[0, 0], [.125, .25], [.25, .125],
              [9, 9], [9.125, 9.25], [9.25, 9.125]]
    cases = [
        ("FP32 decimal", original, np.float32, .1, .08, True),
        ("FP32 dyadic", dyadic, np.float32, .125, .125, False),
        ("FP64 decimal", original, np.float64, .1, .08, False),
    ]
    for name, data, dtype, offset, exact_sse, scale_aware in cases:
        print(f"KMeans case: {name}")
        X = np.asarray(data, dtype=dtype)
        Xg = cp.asarray(X)
        model = KMeans(n_clusters=2, random_state=42, n_init=10,
                       output_type="cupy")
        labels = host(cp, model.fit_predict(Xg), "KMeans labels")
        centers = host(cp, model.cluster_centers_, "KMeans centers")
        check_partition(labels, np.array([0, 0, 0, 1, 1, 1]))
        require(centers.shape == (2, 2), "Unexpected center shape")
        np.testing.assert_allclose(centers[np.argsort(centers[:, 0])],
                                   [[offset, offset], [9 + offset, 9 + offset]],
                                   atol=1e-4, rtol=1e-5)
        pred = host(cp, model.predict(Xg), "KMeans predictions")
        np.testing.assert_array_equal(pred, labels)
        # Validate the reference against the analytical objective as well.
        X64 = X.astype(np.float64)
        oracle = sum(float(np.sum((g - g.mean(axis=0)) ** 2))
                     for g in (X64[:3], X64[3:]))
        np.testing.assert_allclose(oracle, exact_sse, atol=1e-6, rtol=0)
        check_kmeans_inertia(X, labels, centers, float(model.inertia_),
                             scale_aware=scale_aware)
        print(f"Labels: {labels}; centers:\n{centers}")


def test_dbscan(cp) -> None:
    from cuml.cluster import DBSCAN

    X = cp.array([[0, 0], [.1, 0], [0, .1], [.1, .1],
                  [5, 5], [5.1, 5], [5, 5.1], [5.1, 5.1],
                  [20, -20]], dtype=cp.float32)
    model = DBSCAN(eps=.25, min_samples=3, output_type="cupy")
    labels = host(cp, model.fit_predict(X), "DBSCAN labels")
    require(labels.shape == (9,), "Unexpected DBSCAN label shape")
    check_partition(labels[:8], np.repeat([0, 1], 4))
    require(labels[8] == -1, "DBSCAN did not identify the noise point")
    print(f"Labels: {labels}")


def test_pca(cp) -> None:
    from cuml.decomposition import PCA

    # Distinct eigenvalues; test projection matrices, not eigenvector signs.
    X = np.array([[-3, 0, 0], [3, 0, 0], [0, -2, 0], [0, 2, 0],
                  [0, 0, -1], [0, 0, 1]], dtype=np.float32) + [10, 20, 30]
    X = X.astype(np.float32)
    model = PCA(n_components=2, output_type="cupy")
    Xg = cp.asarray(X)
    Zg = model.fit_transform(Xg)
    Z = host(cp, Zg, "PCA transformed data")
    components = host(cp, model.components_, "PCA components")
    variances = host(cp, model.explained_variance_, "PCA variances")
    ratios = host(cp, model.explained_variance_ratio_, "PCA variance ratios")
    require(Z.shape == (6, 2) and components.shape == (2, 3), "PCA shape mismatch")
    centered = X.astype(np.float64) - X.mean(axis=0)
    cov = centered.T @ centered / (len(X) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    basis = eigvecs[:, -2:]
    proj = basis @ basis.T
    np.testing.assert_allclose(variances, eigvals[::-1][:2], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(ratios, eigvals[::-1][:2] / eigvals.sum(), atol=1e-5)
    np.testing.assert_allclose(components @ components.T, np.eye(2), atol=1e-4)
    np.testing.assert_allclose(components.T @ components, proj, atol=1e-4)
    reconstructed = host(cp, model.inverse_transform(Zg), "PCA inverse transform")
    np.testing.assert_allclose(reconstructed, centered @ proj + X.mean(axis=0), atol=1e-4)
    print(f"Explained variance: {variances}; ratio: {ratios}")


def test_linear_regression(cudf, cp) -> None:
    from cuml.linear_model import LinearRegression

    # Exercise cuDF input / CuPy output interoperability.
    X = np.array([[-2, -1], [-1, 2], [0, 0], [1, -2], [2, 1], [3, 4]], dtype=np.float32)
    y = (X @ np.array([2, -3], dtype=np.float32) + 4).astype(np.float32)
    frame = cudf.DataFrame({"x0": X[:, 0], "x1": X[:, 1]})
    model = LinearRegression(fit_intercept=True, output_type="cupy")
    model.fit(frame, cudf.Series(y))
    coef = host(cp, model.coef_, "linear regression coefficients").reshape(-1)
    raw_intercept = model.intercept_
    intercept = float(cp.asnumpy(raw_intercept).item() if isinstance(raw_intercept, cp.ndarray)
                      else np.asarray(raw_intercept).item())
    np.testing.assert_allclose(coef, [2, -3], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(intercept, 4, atol=1e-4)
    Xt = np.array([[4, -1], [-3, 5], [2, 3]], dtype=np.float32)
    test_frame = cudf.DataFrame({"x0": Xt[:, 0], "x1": Xt[:, 1]})
    pred = host(cp, model.predict(test_frame), "linear regression prediction")
    np.testing.assert_allclose(pred, Xt @ [2, -3] + 4, atol=1e-4, rtol=1e-4)
    print(f"Coefficients: {coef}; intercept: {intercept:.6f}; predictions: {pred}")


def classification_data():
    rng = np.random.default_rng(42)
    # Clearly separated classes, independent train/test data.
    def make(n):
        y = np.repeat([0, 1], n // 2).astype(np.int32)
        X = rng.normal(0, .35, (n, 4)).astype(np.float32)
        X += (2 * y[:, None] - 1).astype(np.float32) * 3
        order = rng.permutation(n)
        return X[order], y[order]
    return (*make(512), *make(128))


def check_classifier(cp, model, name: str) -> None:
    X, y, Xt, yt = classification_data()
    model.fit(cp.asarray(X), cp.asarray(y))
    Xtg = cp.asarray(Xt)
    pred = host(cp, model.predict(Xtg), f"{name} predictions")
    prob = host(cp, model.predict_proba(Xtg), f"{name} probabilities")
    # Class labels are metadata; some versions expose them on the host.
    raw_classes = model.classes_
    classes = cp.asnumpy(raw_classes) if isinstance(raw_classes, cp.ndarray) else np.asarray(raw_classes)
    np.testing.assert_array_equal(classes, [0, 1])
    require(pred.shape == yt.shape and prob.shape == (len(yt), 2), "Unexpected prediction shape")
    require(((prob >= -1e-6) & (prob <= 1 + 1e-6)).all(), "Invalid probabilities")
    np.testing.assert_allclose(prob.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_array_equal(pred, classes[np.argmax(prob, axis=1)])
    accuracy = float(np.mean(pred == yt))
    require(accuracy >= .98, f"{name} accuracy too low: {accuracy:.4f}")
    print(f"Held-out accuracy: {accuracy:.4f}; test samples: {len(yt)}")


def test_logistic_regression(cp) -> None:
    from cuml.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=500, output_type="cupy")
    check_classifier(cp, model, "LogisticRegression")


def test_random_forest(cp) -> None:
    from cuml.ensemble import RandomForestClassifier

    model = RandomForestClassifier(n_estimators=32, max_depth=6, random_state=42,
                                   n_streams=1, output_type="cupy")
    check_classifier(cp, model, "RandomForestClassifier")


def test_nearest_neighbors(cp) -> None:
    from cuml.neighbors import NearestNeighbors

    X = np.array([[0, 0], [2, 0], [0, 5], [7, 7], [-3, 1]], dtype=np.float32)
    Q = np.array([[.4, .3], [6.5, 7.2], [-2.5, .8]], dtype=np.float32)
    model = NearestNeighbors(n_neighbors=3, algorithm="brute", metric="euclidean",
                             output_type="cupy")
    model.fit(cp.asarray(X))
    distances, indices = model.kneighbors(cp.asarray(Q))
    d = host(cp, distances, "neighbor distances")
    idx = host(cp, indices, "neighbor indices")
    ref = np.linalg.norm(Q[:, None, :] - X[None, :, :], axis=2)
    expected = np.argsort(ref, axis=1)[:, :3]
    np.testing.assert_array_equal(idx, expected)
    np.testing.assert_allclose(d, np.take_along_axis(ref, expected, axis=1), atol=1e-4, rtol=1e-4)
    print(f"Indices:\n{idx}\nDistances:\n{d}")


def test_large_kmeans(cp, rows: int, features: int) -> None:
    from cuml.cluster import KMeans

    rng = np.random.default_rng(0)
    groups = np.arange(rows, dtype=np.int32) % 4
    rng.shuffle(groups)
    X = rng.normal(0, .2, size=(rows, features)).astype(np.float32)
    X[:, 0] += (groups * 8).astype(np.float32)
    expected_centers = np.stack([X[groups == i].mean(axis=0, dtype=np.float64)
                                 for i in range(4)])
    print(f"Synthetic data: {rows:,} rows x {features:,} features ({X.nbytes / 2**20:.2f} MiB input)")
    t0 = time.perf_counter()
    Xg = cp.asarray(X)
    model = KMeans(n_clusters=4, random_state=42, n_init=3, max_iter=100, output_type="cupy")
    labels = host(cp, model.fit_predict(Xg), "large KMeans labels")
    centers = host(cp, model.cluster_centers_, "large KMeans centers")
    cp.cuda.Device().synchronize()
    elapsed = time.perf_counter() - t0
    check_partition(labels, groups)
    require(centers.shape == (4, features), "Unexpected large KMeans center shape")
    np.testing.assert_allclose(centers[np.argsort(centers[:, 0])], expected_centers,
                               atol=2e-3, rtol=1e-4)
    inertia = float(model.inertia_)
    require(np.isfinite(inertia) and inertia > 0, "Invalid inertia")
    expected_inertia = sum(float(np.sum((X[groups == i] - expected_centers[i]) ** 2))
                           for i in range(4))
    np.testing.assert_allclose(inertia, expected_inertia, rtol=2e-3, atol=1e-3)
    print(f"Inertia: {inertia:.6f}; transfer + fit + materialize: {elapsed:.3f} sec")


def test_umap(cp) -> None:
    from cuml.manifold import UMAP

    # UMAP embeddings are not unique. Check shape, finiteness and non-collapse.
    X, _, _, _ = classification_data()
    model = UMAP(n_neighbors=15, n_components=2, random_state=42, output_type="cupy")
    Z = host(cp, model.fit_transform(cp.asarray(X)), "UMAP embedding")
    require(Z.shape == (len(X), 2), "Unexpected UMAP shape")
    require(np.max(np.std(Z.astype(np.float64), axis=0)) > 1e-3, "Collapsed UMAP embedding")
    print(f"Embedding shape: {Z.shape}; std: {Z.std(axis=0)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a basic cuML smoke test.")
    parser.add_argument("--rows", type=int, default=50_000,
                        help="Rows for large KMeans (default: 50,000)")
    parser.add_argument("--features", type=int, default=16,
                        help="Features for large KMeans (default: 16)")
    parser.add_argument("--skip-large", action="store_true", help="Skip large KMeans")
    parser.add_argument("--with-umap", action="store_true", help="Also test UMAP")
    parser.add_argument("--check-deps", action="store_true",
                        help="Also require environment-wide pip check to pass")
    parser.add_argument("--verbose", action="store_true", help="Print full traceback on failure")
    args = parser.parse_args()
    if args.rows < 8 or args.features < 2:
        parser.error("--rows must be >= 8 and --features must be >= 2")

    print_header("cuML smoke test")
    results: list[bool] = []
    failed: list[str] = []
    t0 = time.perf_counter()

    def step(name, func, sync=None):
        ok = run_step(name, func, sync=sync, verbose=args.verbose)
        results.append(ok)
        if not ok:
            failed.append(name)
        return ok

    step("nvidia-smi before test", check_nvidia_smi)
    if args.check_deps:
        step("pip check (whole environment)", check_dependencies)

    holder = {}
    def step_import():
        holder["cudf"], holder["cp"] = import_rapids()

    if step("import cuDF, CuPy, cuML, RMM and scikit-learn", step_import):
        cudf, cp = holder["cudf"], holder["cp"]
        sync = lambda: cp.cuda.Device().synchronize()
        if step("CUDA device and matrix multiplication", lambda: test_cuda(cp), sync):
            tests = [
                ("KMeans clustering", lambda: test_kmeans(cp)),
                ("DBSCAN clustering and noise", lambda: test_dbscan(cp)),
                ("PCA against NumPy eigendecomposition", lambda: test_pca(cp)),
                ("linear regression and cuDF interoperability", lambda: test_linear_regression(cudf, cp)),
                ("logistic regression classification", lambda: test_logistic_regression(cp)),
                ("random forest classification", lambda: test_random_forest(cp)),
                ("nearest neighbors against NumPy", lambda: test_nearest_neighbors(cp)),
            ]
            if args.with_umap:
                tests.append(("UMAP embedding", lambda: test_umap(cp)))
            if not args.skip_large:
                tests.append(("large synthetic KMeans", lambda: test_large_kmeans(cp, args.rows, args.features)))
            for name, func in tests:
                step(name, func, sync)
        else:
            print("CUDA device test failed. Aborting remaining numerical tests.")
    else:
        print("Required modules could not be imported. Aborting numerical tests.")

    step("nvidia-smi after test", check_nvidia_smi)
    print_header("summary")
    print(f"passed: {sum(results)}/{len(results)}")
    print(f"total elapsed: {time.perf_counter() - t0:.3f} sec")
    if failed:
        print("Failed checks: " + "; ".join(failed))
        print("RESULT: NG - at least one cuML smoke test check failed.")
        return 1
    print("RESULT: OK - cuML appears to be working.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
