"""
Generate Experiment 6 comparison charts and results_summary.csv.
Place this script beside run1.txt, run2.txt, and run3.txt.
Run: py plot_results.py
"""
import csv
import re
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RUN_FILES = [ROOT / f"run{i}.txt" for i in range(1, 4)]

def read_log(path):
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")

def extract(pattern, text, label):
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Could not find {label} in {path.name if 'path' in globals() else 'run log'}.")
    return float(match.group(1))

rows = []
for index, path in enumerate(RUN_FILES, start=1):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}; keep it beside this script.")
    text = read_log(path)
    def get(pattern, label):
        match = re.search(pattern, text)
        if not match:
            raise ValueError(f"Could not find {label} in {path.name}.")
        return float(match.group(1))
    rows.append({
        "Run": f"Run {index}",
        "Uncoalesced_ms": get(r"Uncoalesced\s*:\s*([\d.]+)\s*ms", "uncoalesced time"),
        "Uncoalesced_GBps": get(r"Uncoalesced\s*:\s*[\d.]+\s*ms\s*\|\s*([\d.]+)\s*GB/s", "uncoalesced bandwidth"),
        "Coalesced_ms": get(r"Coalesced\s*:\s*([\d.]+)\s*ms", "coalesced time"),
        "Coalesced_GBps": get(r"Coalesced\s*:\s*[\d.]+\s*ms\s*\|\s*([\d.]+)\s*GB/s", "coalesced bandwidth"),
        "Speedup": get(r"Speedup\s*\(uncoalesced\s*/\s*coalesced\)\s*=\s*([\d.]+)x", "transpose speedup"),
        "NaiveMatmul_ms": get(r"Naive matmul:\s*([\d.]+)\s*ms", "matrix multiplication time"),
        "NaiveMatmul_GFLOPS": get(r"Naive matmul:\s*[\d.]+\s*ms\s*\|\s*([\d.]+)\s*GFLOPS", "matrix multiplication GFLOPS"),
    })

def grouped_chart(title, ylabel, series, filename, lower_is_better=False):
    x = list(range(len(rows)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    count = len(series)
    for i, (label, values) in enumerate(series.items()):
        positions = [j + (i - (count - 1) / 2) * width for j in x]
        bars = ax.bar(positions, values, width=width, label=label)
        ax.bar_label(bars, fmt="%.3g", padding=3, fontsize=9)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [r["Run"] for r in rows])
    if count > 1:
        ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Created", filename)

grouped_chart(
    "Matrix Transpose Execution Time",
    "Average kernel time (ms) — lower is better",
    {"Uncoalesced": [r["Uncoalesced_ms"] for r in rows],
     "Coalesced": [r["Coalesced_ms"] for r in rows]},
    "graph1_transpose_time.png"
)
grouped_chart(
    "Matrix Transpose Effective Memory Bandwidth",
    "Effective bandwidth (GB/s) — higher is better",
    {"Uncoalesced": [r["Uncoalesced_GBps"] for r in rows],
     "Coalesced": [r["Coalesced_GBps"] for r in rows]},
    "graph2_transpose_bandwidth.png"
)
fig, ax = plt.subplots(figsize=(8.5, 5.2))
bars = ax.bar([r["Run"] for r in rows], [r["Speedup"] for r in rows])
ax.bar_label(bars, fmt="%.2fx", padding=3)
ax.set_title("Coalesced Transpose Speedup")
ax.set_ylabel("Speedup (×) — higher is better")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ROOT / "graph3_transpose_speedup.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Created graph3_transpose_speedup.png")

grouped_chart(
    "Naive Matrix Multiplication Execution Time",
    "Average kernel time (ms) — lower is better",
    {"Naive matmul": [r["NaiveMatmul_ms"] for r in rows]},
    "graph4_naive_matmul_time.png"
)
grouped_chart(
    "Naive Matrix Multiplication Throughput",
    "Performance (GFLOPS) — higher is better",
    {"Naive matmul": [r["NaiveMatmul_GFLOPS"] for r in rows]},
    "graph5_naive_matmul_gflops.png"
)

csv_path = ROOT / "results_summary.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print("Created results_summary.csv")
