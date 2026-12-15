# Glacier.Plot Benchmarks

All measurements below were collected on the reference workstation in `Release` x64 configuration during the `v2.0.0` verification run.

## Test Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 logical threads, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (CUDA + Vulkan)
- **Integrated GPU:** AMD Radeon 890M (`gfx1150` ROCm/HIP COv5 + Vulkan)
- **Memory & OS:** Windows 11 (`x64`)
- **Runtime:** `.NET 10` (`Release` x64)

## Commands

```powershell
# Multi-backend v2.0.0 compute, update, and rendering benchmark suite
.\benchmarks\Glacier.Plot.Benchmarks\bin\Release\net10.0\Glacier.Plot.Benchmarks.exe --v2

# Default CPU SIMD + GPU decimation runner
dotnet run --project benchmarks/Glacier.Plot.Benchmarks/Glacier.Plot.Benchmarks.csproj -c Release

# Full BenchmarkDotNet suite (optional)
dotnet run --project benchmarks/Glacier.Plot.Benchmarks/Glacier.Plot.Benchmarks.csproj -c Release -- --bdn --filter "*"
```

## Measured CPU SIMD Decimation (`v2.0.0`)

| Kernel & Backend | Workload Scale | Measured Latency | Throughput |
| :--- | :--- | ---: | ---: |
| `LttbKernels.DownsampleUniform` (CPU SIMD) | 100,000 pts -> 1,920 px | 0.069 ms | 1,453.4 M pts/s |
| `LttbKernels.DownsampleUniform` (CPU SIMD) | 1,000,000 pts -> 1,920 px | 0.299 ms | 3,341.4 M pts/s |
| `LttbKernels.DownsampleUniform` (CPU SIMD) | 10,000,000 pts -> 1,920 px | 2.461 ms | 4,063.4 M pts/s |
| `MinMaxKernels.DownsampleUniform` (CPU SIMD) | 10,000,000 pts -> 1,920 px | 1.685 ms | 5,935.5 M pts/s |

## Multi-Backend GPU & Statistical Compute (`1M pts -> 2k` & `100k x 256` KDE)

| Operation | Workload | Backend (`GpuTarget`) | Measured Latency | Throughput |
| :--- | :--- | :--- | ---: | ---: |
| `GpuPlotAccelerator.MinMaxDownsample` | 1,000,000 pts -> 2,000 px | `Cpu` (AVX-512 Parallel) | 0.444 ms | 2,253.3 M pts/s |
| `GpuPlotAccelerator.MinMaxDownsample` | 1,000,000 pts -> 2,000 px | `Nvidia` (RTX 4060 CUDA) | 0.800 ms | 1,250.6 M pts/s |
| `GpuPlotAccelerator.MinMaxDownsample` | 1,000,000 pts -> 2,000 px | `Amd` (Radeon 890M HIP) | 0.816 ms | 1,225.8 M pts/s |
| `GpuPlotAccelerator.MinMaxDownsample` | 1,000,000 pts -> 2,000 px | `Vulkan` (SPIR-V 1.3) | 0.971 ms | 1,030.0 M pts/s |
| `GpuStatsAccelerator.EvaluateKde` | 100,000 samples x 256 grid | `Cpu` (SIMD Parallel) | 1.248 ms | 20,519.2 M evals/s |
| `GpuStatsAccelerator.EvaluateKde` | 100,000 samples x 256 grid | `Nvidia` (RTX 4060 CUDA) | 2.254 ms | 11,358.0 M evals/s |
| `GpuStatsAccelerator.EvaluateKde` | 100,000 samples x 256 grid | `Amd` (Radeon 890M HIP) | 5.192 ms | 4,930.3 M evals/s |
| `GpuStatsAccelerator.EvaluateKde` | 100,000 samples x 256 grid | `Vulkan` (SPIR-V 1.3) | 3.655 ms | 7,003.5 M evals/s |

## Chart Updates, Domain Plots & Multi-Format Export (`v2.0.0`)

| Operation | Configuration | Measured Latency | Output / Allocations |
| :--- | :--- | ---: | ---: |
| `SignalPlot.UpdateData` | 100,000 floats (steady state, 200x) | 0.007 ms/op | 0 B alloc/op |
| `OhlcPlot` render + PNG | 250 bars, 1280x720 | 9.56 ms | 140.9 KB PNG |
| `OhlcPlot` render + JPEG (`q=90`) | 250 bars, 1280x720 | 30.02 ms | 98.5 KB JPEG |
| `OhlcPlot` render + WebP (lossless) | 250 bars, 1280x720 | 39.30 ms | 49.9 KB WebP |
| `ContourPlot` (Marching Squares) | 48x48 grid, 12 levels, 800x600 | 20.23 ms | 323.0 KB PNG |
| `Surface3DPlot` (depth-sorted mesh) | 48x48 grid, shaded wireframe, 800x600 | 320.36 ms | 316.4 KB PNG |
