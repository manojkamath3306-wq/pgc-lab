# Experiment 6 — CUDA Memory Optimization and GPU Performance

## Overview

This project implements and measures two CUDA matrix-transpose approaches and a naive CUDA matrix-multiplication kernel. It records kernel execution time, estimates effective transpose memory bandwidth, calculates transpose speedup, and verifies output correctness.

**The submitted code and logs demonstrate successful PASS results for the tested configurations.** The performance figures are measurements from this system and are not universal GPU benchmarks.

## Objectives

- Compare a transpose with uncoalesced global-memory access against a shared-memory tiled transpose.
- Observe how coalesced global-memory transactions affect effective bandwidth and runtime.
- Implement a straightforward CUDA matrix multiplication kernel and measure its throughput.
- Verify transpose results and sample-check matrix multiplication results against a CPU reference.
- Save repeated runs, produce comparison graphs, and document the results.

## Project contents

| Path | Description |
|---|---|
| `exp6.cu` | CUDA source for transpose and naive matrix multiplication |
| `exp6.exe` | Compiled Windows executable included as a convenience; rebuild on the target machine |
| `run1.txt`–`run3.txt` | Three saved experiment runs, normalized to UTF-8 |
| `plot_results.py` | Python script that parses the run logs and creates charts/CSV |
| `results_summary.csv` | Parsed measurements for all three runs |
| `graph1_transpose_time.png` | Uncoalesced/coalesced transpose timing comparison |
| `graph2_transpose_bandwidth.png` | Effective transpose bandwidth comparison |
| `graph3_transpose_speedup.png` | Coalesced transpose speedup by run |
| `graph4_naive_matmul_time.png` | Naive matrix multiplication timing |
| `graph5_naive_matmul_gflops.png` | Naive matrix multiplication throughput |
| `screenshots/` | Labeled screenshots of the setup, runs, and plotting issue |

## System and build environment

Recorded from the successful terminal output and compile command:

- Operating system: Windows
- GPU: NVIDIA RTX 4500 Ada Generation
- Compute capability: 8.9
- CUDA target architecture: `sm_89`
- CUDA compiler command used successfully: `nvcc` with the 64-bit MSVC host compiler (`HostX64\x64`)
- Visual Studio toolchain path used for the successful build: `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\14.51.36231\bin\HostX64\x64`

The available screenshots show the compiler initially failing to locate `cl.exe` and later `cudafe++` crashing with an access violation when the default host compiler was selected. The successful build explicitly selected the 64-bit MSVC compiler using `-ccbin`. The README does not assume the same Visual Studio path will exist on another computer.

## Build and run

Open PowerShell in the project directory. The command below uses the host compiler path that succeeded in this recorded environment; adjust it if your MSVC installation differs.

```powershell
nvcc -ccbin "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC\14.51.36231\bin\HostX64\x64" -O0 -arch=sm_89 -o exp6.exe exp6.cu
.\exp6.exe
```

The program accepts optional matrix dimensions:

```powershell
.\exp6.exe 4096 1024
```

The first argument sets transpose size (`NT`); the second sets matrix multiplication size (`NM`). Defaults in the source are 4096 and 1024.

## Implementation summary

### Part A — Matrix transpose

The uncoalesced kernel maps each thread to an input element and writes the transposed element using a transposed global-memory access pattern. The coalesced kernel stages a `32 × 33` shared-memory tile, synchronizes threads, and then writes the transposed tile. The extra shared-memory column avoids a square tile layout that can cause shared-memory bank conflicts.

Both kernels are timed using CUDA events after a warm-up launch. Each transpose timing is averaged over 20 launches. The host copies the result back and checks the full transpose against the input.

Effective bandwidth is estimated as:

`Bandwidth (GB/s) = 2 × matrix_bytes / kernel_time_seconds / 10^9`

The factor of two accounts for reading and writing the matrix. This is an effective bandwidth estimate, not a direct measurement of physical DRAM traffic.

### Part B — Naive matrix multiplication

Each CUDA thread computes one output element using a loop over the reduction dimension. The kernel uses a `16 × 16` thread block. It is warmed up, then timed over five launches using CUDA events. The program reports estimated GFLOPS and checks 20 randomly selected output elements against a CPU double-precision reference with a tolerance.

## Results

The three saved logs report these measurements:

| Run | Uncoalesced transpose (ms) | Coalesced transpose (ms) | Speedup | Naive matmul (ms) | Naive matmul (GFLOPS) |
|---|---:|---:|---:|---:|---:|
| Run 1 | 0.719 | 0.368 | 1.95× | 0.898 | 2391.5 |
| Run 2 | 0.719 | 0.370 | 1.94× | 0.892 | 2407.2 |
| Run 3 | 0.719 | 0.370 | 1.95× | 0.902 | 2381.5 |
| **Mean** | **0.719** | **0.369** | **1.95×** | **0.897** | **2393.4** |

Mean effective transpose bandwidth was **186.6 GB/s** for the uncoalesced kernel and **363.6 GB/s** for the coalesced kernel. All three saved runs show `PASS` for both transpose methods and matrix multiplication.

### Graphs

#### Graph 1 — Transpose execution time

![Transpose execution time](graph1_transpose_time.png)

#### Graph 2 — Transpose effective memory bandwidth

![Transpose bandwidth](graph2_transpose_bandwidth.png)

#### Graph 3 — Coalesced transpose speedup

![Transpose speedup](graph3_transpose_speedup.png)

#### Graph 4 — Naive matrix multiplication execution time

![Naive matrix multiplication time](graph4_naive_matmul_time.png)

#### Graph 5 — Naive matrix multiplication throughput

![Naive matrix multiplication GFLOPS](graph5_naive_matmul_gflops.png)

## Discussion

Across the three saved runs, the coalesced transpose takes about half the time of the uncoalesced version and reports nearly twice the effective bandwidth. This is consistent with the intended benefit of arranging global-memory accesses so neighboring threads access neighboring elements. The measured speedup is around **1.95×** for these runs.

The naive matrix multiplication results are also consistent across the three recorded runs, with execution time around **0.897 ms** and throughput around **2393.4 GFLOPS**. This kernel is a baseline implementation; it does not use shared-memory tiling or other matrix-multiplication optimizations.

Small run-to-run variations are expected from GPU clocks, scheduling, and system activity. Use the saved run logs as the source of truth for the table and charts.

## Recreate the charts

Python 3 and Matplotlib are required. From PowerShell in the project folder:

```powershell
py -m pip install matplotlib
py .\plot_results.py
```

The script detects UTF-16 and UTF-8 input logs, then writes the five PNG charts and `results_summary.csv` into the project directory.

## Screenshot guide

The screenshots below are included as evidence of the recorded workflow. Each filename is descriptive; the README labels them in sequence. The screenshots include both successful steps and troubleshooting context.

### Screenshot 01 — Compilation troubleshooting and first successful CUDA run

![Compilation troubleshooting and first successful CUDA run](screenshots/01_compilation_troubleshooting_and_first_success.png)

### Screenshot 02 — Successful run output and saving run1.txt

![Successful run output and saving run1.txt](screenshots/02_successful_run_and_saved_run1.png)

### Screenshot 03 — Capturing program output in a text log

![Capturing program output in a text log](screenshots/03_run_log_capture.png)

### Screenshot 04 — PowerShell output showing repeated experiment runs

![PowerShell output showing repeated experiment runs](screenshots/04_powerShell_multiple_runs.png)

### Screenshot 05 — Saved run files and recorded results

![Saved run files and recorded results](screenshots/05_run_files_and_results_listing.png)

### Screenshot 06 — Python plotting-script UTF-8 decoding error

![Python plotting-script UTF-8 decoding error](screenshots/06_plot_script_encoding_error.png)

### Screenshot 07 — CUDA source file and experiment output

![CUDA source file and experiment output](screenshots/07_source_and_experiment_output.png)


## Conclusion

The experiment successfully demonstrates correctness-checked CUDA matrix transpose and naive matrix multiplication on the NVIDIA RTX 4500 Ada. The coalesced transpose is faster than the uncoalesced version in all three saved runs, with an average speedup of **1.95×**. The source, run logs, plotting script, CSV summary, graphs, and screenshots are included so the results can be reproduced and reviewed.

---
