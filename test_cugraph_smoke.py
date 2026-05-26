#!/usr/bin/env python3
"""
cuGraph smoke test.

Usage:
    python test_cugraph_smoke.py
    python test_cugraph_smoke.py --large-nodes 100000 --large-edges 1000000

This script checks:
  1. nvidia-smi availability
  2. cudf / cugraph import and versions
  3. graph construction from cudf edge list
  4. weak/undirected connected components
  5. triangle_count on a known triangle graph
  6. pagerank on a small directed graph
  7. SSSP on a known weighted directed graph
  8. large-ish graph construction + pagerank
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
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

    for line in result.stdout.splitlines()[:15]:
        print(line)


def import_rapids():
    import cudf  # type: ignore
    import cugraph  # type: ignore

    print(f"cuDF version   : {cudf.__version__}")
    print(f"cuGraph version: {cugraph.__version__}")

    return cudf, cugraph


def make_graph_from_edgelist(
    cudf,
    cugraph,
    edges,
    *,
    directed: bool,
    weighted: bool = True,
    renumber: bool = False,
):
    """
    Build a cuGraph Graph from a Python list of edges.

    edges:
      weighted=True:
        [(src, dst, weight), ...]
      weighted=False:
        [(src, dst), ...]
    """
    if weighted:
        pdf = pd.DataFrame(edges, columns=["src", "dst", "weight"])
        pdf["src"] = pdf["src"].astype("int32")
        pdf["dst"] = pdf["dst"].astype("int32")
        pdf["weight"] = pdf["weight"].astype("float32")

        gdf = cudf.from_pandas(pdf)

        G = cugraph.Graph(directed=directed)
        G.from_cudf_edgelist(
            gdf,
            source="src",
            destination="dst",
            edge_attr="weight",
            renumber=renumber,
        )
    else:
        pdf = pd.DataFrame(edges, columns=["src", "dst"])
        pdf["src"] = pdf["src"].astype("int32")
        pdf["dst"] = pdf["dst"].astype("int32")

        gdf = cudf.from_pandas(pdf)

        G = cugraph.Graph(directed=directed)
        G.from_cudf_edgelist(
            gdf,
            source="src",
            destination="dst",
            renumber=renumber,
        )

    return G


def to_pandas_sorted(df, by: str) -> pd.DataFrame:
    pdf = df.to_pandas()
    return pdf.sort_values(by).reset_index(drop=True)


def find_column(df, candidates: list[str]) -> str:
    columns = list(df.columns)
    for c in candidates:
        if c in columns:
            return c
    raise KeyError(f"Could not find any of {candidates}; actual columns={columns}")


def test_graph_construction(cudf, cugraph) -> None:
    edges = [
        (0, 1, 1.0),
        (1, 2, 2.0),
        (2, 3, 3.0),
        (3, 0, 4.0),
    ]

    G = make_graph_from_edgelist(
        cudf,
        cugraph,
        edges,
        directed=False,
        weighted=True,
        renumber=False,
    )

    print(f"number_of_vertices: {G.number_of_vertices()}")
    print(f"number_of_edges   : {G.number_of_edges()}")

    assert G.number_of_vertices() == 4
    assert G.number_of_edges() >= 4


def test_connected_components(cudf, cugraph) -> None:
    """
    Known undirected graph:

      component A: 0 -- 1 -- 2 -- 3, plus 0 -- 2
      component B: 4 -- 5

    Expected number of connected components: 2
    """
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (0, 2),
        (4, 5),
    ]

    G = make_graph_from_edgelist(
        cudf,
        cugraph,
        edges,
        directed=False,
        weighted=False,
        renumber=False,
    )

    if hasattr(cugraph, "connected_components"):
        cc = cugraph.connected_components(G)
    elif hasattr(cugraph, "weakly_connected_components"):
        cc = cugraph.weakly_connected_components(G)
    else:
        raise RuntimeError("No connected_components or weakly_connected_components API found.")

    pdf = cc.to_pandas()

    vertex_col = find_column(pdf, ["vertex", "vertices"])
    label_col = find_column(pdf, ["labels", "label", "component"])

    pdf = pdf.sort_values(vertex_col).reset_index(drop=True)

    print(pdf)

    assert len(pdf) == 6

    labels = dict(zip(pdf[vertex_col], pdf[label_col]))

    comp_0 = labels[0]
    comp_4 = labels[4]

    assert labels[1] == comp_0
    assert labels[2] == comp_0
    assert labels[3] == comp_0
    assert labels[5] == comp_4
    assert comp_0 != comp_4

    n_components = pdf[label_col].nunique()
    print(f"number of components: {n_components}")

    assert n_components == 2


def test_triangle_count(cudf, cugraph) -> None:
    """
    Known undirected graph:

        0
       / \\
      1---2---3

    Vertices 0, 1, 2 participate in one triangle.
    Vertex 3 participates in no triangle.
    """
    edges = [
        (0, 1),
        (1, 2),
        (2, 0),
        (2, 3),
    ]

    G = make_graph_from_edgelist(
        cudf,
        cugraph,
        edges,
        directed=False,
        weighted=False,
        renumber=False,
    )

    if not hasattr(cugraph, "triangle_count"):
        raise RuntimeError("cugraph.triangle_count is not available in this environment.")

    tc = cugraph.triangle_count(G)
    pdf = tc.to_pandas()

    vertex_col = find_column(pdf, ["vertex", "vertices"])
    count_col = find_column(pdf, ["counts", "count"])

    pdf = pdf.sort_values(vertex_col).reset_index(drop=True)

    print(pdf)

    counts = dict(zip(pdf[vertex_col], pdf[count_col]))

    assert counts.get(0, 0) == 1
    assert counts.get(1, 0) == 1
    assert counts.get(2, 0) == 1
    assert counts.get(3, 0) == 0

    total_vertex_triangle_counts = int(pdf[count_col].sum())
    print(f"sum of per-vertex triangle counts: {total_vertex_triangle_counts}")

    assert total_vertex_triangle_counts == 3


def test_pagerank(cudf, cugraph) -> None:
    """
    Small directed graph.

      0 -> 1
      1 -> 2
      2 -> 0
      2 -> 3
      3 -> 2

    We only check structural sanity:
      - one score per vertex
      - scores are finite
      - scores are non-negative
      - scores approximately sum to 1
    """
    edges = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (2, 0, 1.0),
        (2, 3, 1.0),
        (3, 2, 1.0),
    ]

    G = make_graph_from_edgelist(
        cudf,
        cugraph,
        edges,
        directed=True,
        weighted=True,
        renumber=False,
    )

    pr = cugraph.pagerank(G)
    pdf = pr.to_pandas()

    vertex_col = find_column(pdf, ["vertex", "vertices"])
    pr_col = find_column(pdf, ["pagerank", "PageRank", "score"])

    pdf = pdf.sort_values(vertex_col).reset_index(drop=True)

    print(pdf)

    values = pdf[pr_col].to_numpy()

    assert len(pdf) == 4
    assert np.isfinite(values).all()
    assert (values >= 0).all()

    total = float(values.sum())
    print(f"sum(PageRank) = {total}")

    assert abs(total - 1.0) < 1.0e-3


def test_sssp(cudf, cugraph) -> None:
    """
    Known weighted directed graph.

      0 -> 1 weight 1
      0 -> 2 weight 4
      1 -> 2 weight 2
      1 -> 3 weight 6
      2 -> 3 weight 3

    Expected shortest distances from 0:
      d(0) = 0
      d(1) = 1
      d(2) = 3
      d(3) = 6
    """
    edges = [
        (0, 1, 1.0),
        (0, 2, 4.0),
        (1, 2, 2.0),
        (1, 3, 6.0),
        (2, 3, 3.0),
    ]

    G = make_graph_from_edgelist(
        cudf,
        cugraph,
        edges,
        directed=True,
        weighted=True,
        renumber=False,
    )

    if not hasattr(cugraph, "sssp"):
        raise RuntimeError("cugraph.sssp is not available in this environment.")

    result = cugraph.sssp(G, source=0)
    pdf = result.to_pandas()

    vertex_col = find_column(pdf, ["vertex", "vertices"])
    dist_col = find_column(pdf, ["distance", "distances"])

    pdf = pdf.sort_values(vertex_col).reset_index(drop=True)

    print(pdf)

    distances = dict(zip(pdf[vertex_col], pdf[dist_col]))

    expected = {
        0: 0.0,
        1: 1.0,
        2: 3.0,
        3: 6.0,
    }

    for v, d in expected.items():
        actual = float(distances[v])
        assert abs(actual - d) < 1.0e-5, f"vertex={v}, expected={d}, actual={actual}"


def test_large_graph_pagerank(cudf, cugraph, large_nodes: int, large_edges: int) -> None:
    """
    Large-ish synthetic directed graph.

    This is not a correctness proof. It checks that:
      - a larger cudf edge list can be built
      - a cugraph.Graph can be constructed
      - PageRank completes
      - results are finite and non-negative
    """
    rng = np.random.default_rng(0)

    print(f"Generating synthetic graph: nodes={large_nodes:,}, edges={large_edges:,}")

    src = rng.integers(0, large_nodes, size=large_edges, dtype=np.int32)
    dst = rng.integers(0, large_nodes, size=large_edges, dtype=np.int32)

    # Avoid self-loops only to keep the test graph cleaner.
    mask = src == dst
    dst[mask] = (dst[mask] + 1) % large_nodes

    weight = rng.random(size=large_edges, dtype=np.float32)

    t0 = time.perf_counter()

    gdf = cudf.DataFrame(
        {
            "src": src,
            "dst": dst,
            "weight": weight,
        }
    )

    G = cugraph.Graph(directed=True)
    G.from_cudf_edgelist(
        gdf,
        source="src",
        destination="dst",
        edge_attr="weight",
        renumber=False,
    )

    t1 = time.perf_counter()

    print(f"number_of_vertices: {G.number_of_vertices():,}")
    print(f"number_of_edges   : {G.number_of_edges():,}")
    print(f"graph construction elapsed: {t1 - t0:.3f} sec")

    pr = cugraph.pagerank(G, max_iter=100, tol=1.0e-6)

    # Force materialization back to host.
    pdf = pr.to_pandas()

    t2 = time.perf_counter()

    pr_col = find_column(pdf, ["pagerank", "PageRank", "score"])
    values = pdf[pr_col].to_numpy()

    print(pdf.head())
    print(f"pagerank result rows: {len(pdf):,}")
    print(f"pagerank elapsed    : {t2 - t1:.3f} sec")
    print(f"total elapsed       : {t2 - t0:.3f} sec")

    assert len(pdf) > 0
    assert np.isfinite(values).all()
    assert (values >= 0).all()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a basic cuGraph smoke test.")
    parser.add_argument(
        "--large-nodes",
        type=int,
        default=50_000,
        help="Number of vertices for the large synthetic graph. Default: 50,000",
    )
    parser.add_argument(
        "--large-edges",
        type=int,
        default=300_000,
        help="Number of edges for the large synthetic graph. Default: 300,000",
    )
    parser.add_argument(
        "--skip-large",
        action="store_true",
        help="Skip the large synthetic graph test.",
    )

    args = parser.parse_args()

    print_header("cuGraph smoke test")

    results: list[bool] = []

    results.append(run_step("nvidia-smi before test", check_nvidia_smi))

    rapids_holder = {}

    def step_import() -> None:
        cudf, cugraph = import_rapids()
        rapids_holder["cudf"] = cudf
        rapids_holder["cugraph"] = cugraph

    results.append(run_step("import cudf and cugraph", step_import))

    if "cudf" not in rapids_holder or "cugraph" not in rapids_holder:
        print()
        print("cuDF/cuGraph could not be imported. Aborting remaining tests.")
        return 1

    cudf = rapids_holder["cudf"]
    cugraph = rapids_holder["cugraph"]

    results.append(
        run_step(
            "graph construction from cudf edge list",
            lambda: test_graph_construction(cudf, cugraph),
        )
    )

    results.append(
        run_step(
            "connected components",
            lambda: test_connected_components(cudf, cugraph),
        )
    )

    results.append(
        run_step(
            "triangle count",
            lambda: test_triangle_count(cudf, cugraph),
        )
    )

    results.append(
        run_step(
            "pagerank",
            lambda: test_pagerank(cudf, cugraph),
        )
    )

    results.append(
        run_step(
            "SSSP shortest paths",
            lambda: test_sssp(cudf, cugraph),
        )
    )

    if not args.skip_large:
        results.append(
            run_step(
                "large synthetic graph + pagerank",
                lambda: test_large_graph_pagerank(
                    cudf,
                    cugraph,
                    args.large_nodes,
                    args.large_edges,
                ),
            )
        )

    results.append(run_step("nvidia-smi after test", check_nvidia_smi))

    print_header("summary")

    passed = sum(results)
    total = len(results)

    print(f"passed: {passed}/{total}")

    if all(results):
        print("RESULT: OK - cuGraph appears to be working.")
        return 0
    else:
        print("RESULT: NG - at least one cuGraph check failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
