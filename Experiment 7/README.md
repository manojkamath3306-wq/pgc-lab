# Experiment 7 — Profiling and GPU Utilization

**GPU workload profiling, kernel classification, and transfer/compute overlap**  
**Institution:** KLE Technological University  
**Platform in captured results:** NVIDIA GPU, CUDA-enabled PyTorch, Windows/PowerShell environment

## 1. Aim

Profile a GPU workload to identify time spent in kernels, host-to-device/device-to-host transfers, and idle gaps. Then improve utilization by using pinned host memory, asynchronous copies, two CUDA streams, and double buffering so data transfer can overlap with computation.

## 2. Learning outcomes

- Capture and inspect a GPU timeline using `torch.profiler` and Perfetto.
- Identify host-to-device copies, GPU kernels, and idle gaps in a trace.
- Classify GEMM as expected compute-bound work and elementwise/reduction kernels as expected memory-bound work.
- Compare a pageable-memory, blocking-copy baseline against a pinned-memory, two-stream optimized version.
- Quantify runtime, throughput, GPU busy percentage, and copy/compute overlap.

## 3. Project contents

| File/folder | Purpose |
|---|---|
| `gpu_workload.py` | Baseline and optimized PyTorch CUDA workload |
| `analyze_trace.py` | Summarizes GPU activity from Chrome trace JSON files |
| `plot_results.py` | Generates comparison charts from CSV and trace inputs |
| `trace_baseline.json`, `trace_optimized.json` | Captured profiler traces |
| `smi_baseline.csv`, `smi_optimized.csv` | `nvidia-smi` utilization/memory samples |
| `plots/` | Four generated comparison graphs |
| `screenshots/` | Original captures plus descriptively named copies |

## 4. Workload and optimization

Each batch contains a matrix of shape `16384 × 1024` (about 64 MB as FP32). The workload multiplies it by a `1024 × 1024` weight matrix, applies ReLU and multiply/add elementwise operations, then reduces across each row. The run uses 200 batches and 3 repeated compute stages per batch.

### Baseline

- Pageable host memory
- Default stream
- Blocking host-to-device copy
- Computation followed by blocking device-to-host result copy

### Optimized

- Pinned (page-locked) host memory
- Separate copy and compute CUDA streams
- Two device buffers (double buffering)
- CUDA events protect buffer reuse and order dependent work
- Non-blocking host-to-device and device-to-host transfers

The optimization targets overlap and reduced waiting; it does not change the mathematical workload. The matching checksum in the captured runs is a useful consistency check.

## 5. Setup

The provided manual recommends Python 3.9+, an NVIDIA driver, a CUDA-enabled PyTorch build, and roughly 2 GB free GPU memory. The captured environment used an NVIDIA RTX 4500 Ada Generation GPU (compute capability 8.9).

In PowerShell, open this project folder and check the environment:

```powershell
nvidia-smi
py --version
py -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

If PyTorch is not installed, install a CUDA-enabled build compatible with the installed driver from the official PyTorch installation selector. The manual's example command is:

```powershell
py -m pip install torch --index-url https://download.pytorch.org/whl/cu121
```

If that wheel does not match the system, choose the appropriate command from the official PyTorch selector instead. `torch.cuda.is_available()` should return `True` and the GPU name should print.

## 6. Run the experiment

Run from the directory containing `gpu_workload.py`.

### Baseline run and profiler trace

```powershell
py .\gpu_workload.py --mode baseline --profile
```

### Optimized run and profiler trace

```powershell
py .\gpu_workload.py --mode optimized --profile
```

Each command prints the GPU, mode, batch count, total time, average time per batch, throughput, and checksum. With `--profile`, it also writes the corresponding `trace_baseline.json` or `trace_optimized.json` file.

### Analyze both traces

```powershell
py .\analyze_trace.py .\trace_baseline.json .\trace_optimized.json
```

### Capture live utilization (optional; use separate terminals)

```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1
```

Save baseline and optimized samples as `smi_baseline.csv` and `smi_optimized.csv` respectively. The supplied CSVs are the captured samples used for the charts.

### Generate charts

```powershell
py -m pip install matplotlib
py .\plot_results.py --base-time 2.419 --opt-time 1.513 --batches 200
```

The chart script reads the included trace and CSV files and writes the four PNG graphs into `plots/`. The run-time arguments above are the captured 200-batch workload measurements shown in the screenshots. For a fresh run, replace them with the newly printed total times.

## 7. Results

### End-to-end workload (200 batches)

| Metric | Baseline | Optimized |
|---|---:|---:|
| Total runtime | 2.419 s | 1.513 s |
| Average per batch | 12.09 ms | 7.56 ms |
| Throughput | 82.7 batches/s | 132.2 batches/s |
| Checksum | `4.198830e+09` | `4.198830e+09` |

The optimized run reduced total time by about **37.5%** and improved throughput by about **59.9%**. The baseline-to-optimized speedup is approximately **1.60×**. Matching checksums indicate the compared runs produced the same aggregate result.

### Profiler trace metrics

| Trace metric | Baseline | Optimized |
|---|---:|---:|
| Profiled window | 123.31 ms | 85.56 ms |
| Kernel busy time | 73.53 ms | 74.51 ms |
| GPU busy / window | 59.6% | 87.1% |
| Copy busy time | 43.63 ms | 28.60 ms |
| Copy overlapped with kernels | 0.00 ms | 22.61 ms |
| Idle gaps over 50 μs | 9 | 8 |
| Total time in those gaps | 41.21 ms | 0.46 ms |

The trace shows that kernel busy time stayed nearly the same, while the profiled window became shorter. The optimized trace recorded 22.61 ms of copy/kernel overlap and much less idle-gap time. The profiler's GPU busy/window ratio is a trace-window metric; it is distinct from the sampled utilization percentages in `nvidia-smi`.

### Kernel classification

The analysis script classifies kernel names containing GEMM/cuBLAS/CUTLASS-style hints as compute-bound; other kernels are labeled memory-bound. This is a practical name-based classification for this lab, not a hardware-counter measurement of arithmetic intensity. The workload design and manual expect GEMM to be compute-bound and elementwise operations/reduction to be memory-bound.

## 8. Graphs

### Figure 1 — Sampled GPU utilization over time

![GPU utilization comparison](plots/1_gpu_utilization_over_time.png)

Compares the `nvidia-smi` utilization samples for baseline and optimized runs. The sampled curve reflects monitoring cadence and can miss short bursts.

### Figure 2 — Runtime and throughput

![Runtime and throughput](plots/2_runtime_and_throughput.png)

Shows the 200-batch wall-clock runtime and corresponding batches/second. Optimized processing completes the same batch count faster.

### Figure 3 — Trace busy/idle and overlap

![Trace breakdown](plots/3_trace_breakdown.png)

Compares kernel-busy versus remaining trace-window time and the measured interval where copy activity overlaps kernels. This graph uses profiler trace intervals, not the whole-workload runtime.

### Figure 4 — Optimized kernel time classification

![Kernel classification](plots/4_kernel_classification.png)

Displays accumulated kernel time for the optimized trace, with the script's name-based compute-bound/memory-bound labels.

## 9. Screenshot evidence (captions)

Screenshots are included in `screenshots/`. Each caption identifies the evidence shown; the captures themselves are retained without editing.

1. **Baseline Perfetto timeline** — `screenshots/01_perfetto_baseline_timeline.png`: baseline GPU timeline with activity and gaps visible.
2. **Optimized Perfetto timeline** — `screenshots/02_perfetto_optimized_timeline.png`: optimized trace timeline for comparison.
3. **Perfetto trace details** — `screenshots/03_perfetto_trace_details.png`: selected event/details view within the profiler.
4. **Baseline Perfetto trace view** — `screenshots/04_baseline_profiler_output.png`: baseline trace opened in Perfetto, showing the timeline lanes and activity.
5. **Optimized Perfetto trace view** — `screenshots/05_optimized_profiler_output.png`: optimized trace opened in Perfetto for visual comparison with baseline.
6. **Optimized workload run** — `screenshots/06_optimized_workload_run.png`: optimized 200-batch runtime, throughput, checksum, and trace output.
7. **Trace analysis comparison** — `screenshots/07_trace_analysis_comparison.png`: printed baseline/optimized trace metrics, including utilization and overlap.
8. **Baseline workload run** — `screenshots/08_baseline_workload_run.png`: baseline 200-batch runtime, throughput, checksum, and trace output.
9. **GPU monitoring capture** — `screenshots/09_nvidia_smi_capture.png`: terminal capture of GPU monitoring samples and commands.

## 10. Conclusion

The profiling data identifies transfer and waiting overhead in the baseline workload. Using pinned memory, asynchronous copies, two streams, and double buffering allows copy activity to overlap computation. In the captured 200-batch run, runtime improved from 2.419 s to 1.513 s (about 1.60× speedup), while trace-derived GPU busy/window increased from 59.6% to 87.1%. This demonstrates how profiling can reveal a bottleneck and verify the effect of a targeted optimization.

## 11. Notes

- Results depend on GPU load, driver/runtime versions, clocks, and background applications; repeated timings may vary.
- The supplied trace and CSV files are the evidence used for the included analysis and charts.
- `trace_*.json` files can be opened in Perfetto (https://ui.perfetto.dev/) using the open-trace workflow.
- The profiling trace captures a short profiled window, while printed total runtime covers the full 200-batch timed run; do not compare these as if they were the same measurement.
