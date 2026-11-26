"""Reproduce and evaluate DC-FNCD benchmarks on the official dataset."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR))

from Code_DC_FNCD.dc_fncd_speed import dc_fncd


def compute_graph_metrics(B_true: np.ndarray, B_est: np.ndarray) -> Dict[str, float]:
    """Compute standard causal discovery metrics: Precision, Recall, F1 for skeleton and directed graph, plus SHD."""
    # Undirected Skeleton metrics
    skel_true = (B_true != 0) | (B_true.T != 0)
    skel_est = (B_est != 0) | (B_est.T != 0)

    tp_s = int(np.sum(skel_true & skel_est) // 2)
    fp_s = int(np.sum((~skel_true) & skel_est) // 2)
    fn_s = int(np.sum(skel_true & (~skel_est)) // 2)

    prec_s = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
    rec_s = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
    f1_s = 2 * prec_s * rec_s / (prec_s + rec_s) if (prec_s + rec_s) > 0 else 0.0

    # Directed Graph metrics
    tp_d = int(np.sum((B_true != 0) & (B_est != 0)))
    fp_d = int(np.sum((B_true == 0) & (B_est != 0)))
    fn_d = int(np.sum((B_true != 0) & (B_est == 0)))

    prec_d = tp_d / (tp_d + fp_d) if (tp_d + fp_d) > 0 else 0.0
    rec_d = tp_d / (tp_d + fn_d) if (tp_d + fn_d) > 0 else 0.0
    f1_d = 2 * prec_d * rec_d / (prec_d + rec_d) if (prec_d + rec_d) > 0 else 0.0

    # Structural Hamming Distance (SHD)
    diff = (B_true != 0) ^ (B_est != 0)
    shd = int(np.sum(diff))

    return {
        "skeleton_tp": tp_s,
        "skeleton_fp": fp_s,
        "skeleton_fn": fn_s,
        "skeleton_precision": round(prec_s, 4),
        "skeleton_recall": round(rec_s, 4),
        "skeleton_f1": round(f1_s, 4),
        "directed_tp": tp_d,
        "directed_fp": fp_d,
        "directed_fn": fn_d,
        "directed_precision": round(prec_d, 4),
        "directed_recall": round(rec_d, 4),
        "directed_f1": round(f1_d, 4),
        "shd": shd,
        "true_edges": int(np.sum(B_true != 0)),
        "estimated_edges": int(np.sum(B_est != 0)),
    }


def run_official_dataset_reproduction(
    data_dir: Path,
    alpha: float = 0.01,
    max_k: int = 2,
    n_permutations: int = 20,
    backend: str = "numpy",
    seed: int = 42,
) -> Dict[str, object]:
    """Run reproduction benchmark on official 10-client dataset."""
    metadata_path = data_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    b_true_path = data_dir / "B_true.txt"
    B_true = np.loadtxt(b_true_path, delimiter=",")

    client_files = sorted(list(data_dir.glob("client_*.txt")))
    clients_data = [np.loadtxt(f, delimiter=",") for f in client_files]

    print(f"Loaded {len(clients_data)} clients. Per-client shape: {clients_data[0].shape}")
    print(f"Ground-truth DAG shape: {B_true.shape}, true edges: {int(np.sum(B_true != 0))}")
    print(f"Running DC-FNCD (backend={backend}, n_permutations={n_permutations}, max_k={max_k}, alpha={alpha})...")

    t0 = time.time()
    res = dc_fncd(
        clients_data,
        alpha=alpha,
        max_k=max_k,
        n_permutations=n_permutations,
        backend=backend,
        random_state=seed,
        n_jobs=1,
        verbose=False,
    )
    elapsed = time.time() - t0

    # Construct estimated adjacency matrix
    num_vars = B_true.shape[0]
    B_est = np.zeros((num_vars, num_vars), dtype=float)
    directed_edges = res.get("cpdag", {}).get("directed_edges", [])
    for u, v in directed_edges:
        B_est[int(u), int(v)] = 1.0

    metrics = compute_graph_metrics(B_true, B_est)

    return {
        "config": {
            "num_clients": len(clients_data),
            "num_variables": num_vars,
            "alpha": alpha,
            "max_k": max_k,
            "n_permutations": n_permutations,
            "backend": backend,
            "seed": seed,
        },
        "timing": {
            "elapsed_seconds": round(elapsed, 2),
            "total_ci_tests": res.get("n_ci_tests", 0),
        },
        "metrics": metrics,
        "metadata": metadata,
    }


def main():
    parser = argparse.ArgumentParser(description="DC-FNCD Official Dataset Benchmark Reproduction")
    parser.add_argument("--data-dir", type=Path, default=CURRENT_DIR / "datasets")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--max-k", type=int, default=2)
    parser.add_argument("--n-permutations", type=int, default=20)
    parser.add_argument("--backend", type=str, default="numpy", choices=["numpy", "torch"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=CURRENT_DIR / "results" / "reproduction_summary.json")
    args = parser.parse_args()

    report = run_official_dataset_reproduction(
        data_dir=args.data_dir,
        alpha=args.alpha,
        max_k=args.max_k,
        n_permutations=args.n_permutations,
        backend=args.backend,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================== REPRODUCTION SUMMARY ==================")
    print(f"Elapsed Time: {report['timing']['elapsed_seconds']}s")
    print(f"Total CI Tests: {report['timing']['total_ci_tests']}")
    print("Metrics:")
    for k, v in report["metrics"].items():
        print(f"  {k}: {v}")
    print(f"Saved results to: {args.output}")
    print("==========================================================")


if __name__ == "__main__":
    main()
