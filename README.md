![Glacier.Plot Banner](assets/banner.jpg)

# Glacier.Plot

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet](https://img.shields.io/nuget/v/Glacier.Plot.svg)](https://www.nuget.org/packages/Glacier.Plot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

If you plot telemetry, training curves, or multi-million-row sensor streams in .NET, `Glacier.Plot` (`v2.1.0`) renders publication-ready PNG and SVG charts directly on top of `Glacier.Graphics` without calling into Python or native C++ plotting libraries.

Under the hood, `Figure` and `Chart` read contiguous spans straight from `Glacier.Polaris` columns and `Glacier.Tensor` buffers, downsample oversized series with AVX-512/AVX2/ARM64 NEON LTTB and Min-Max kernels or multi-backend GPU compute (NVIDIA CUDA, AMD ROCm/HIP, Vulkan 1.3, and Apple Silicon Metal 4 `Apple11`), and feed lock-free ring buffers or zero-allocation `SignalPlot.UpdateData` updates into live desktop or notebook views.

![Glacier.Plot Overview](assets/overview.jpg)

| 10M-Point Signal (LTTB Decimated) | Glacier.Polaris Multi-Series Chart |
| :---: | :---: |
| ![10M Telemetry Signal](docs/images/demo_telemetry_10m.png) | ![Polaris Multi-Series Chart](docs/images/demo_polaris_chart.png) |

| Glacier.Tensor 2D Heatmap | Lock-Free Streaming Trace |
| :---: | :---: |
| ![Tensor Colormap Heatmap](docs/images/demo_tensor_heatmap.png) | ![Real-time Streaming Sensor](docs/images/demo_streaming_last_frame.png) |

## Quick Start

```powershell
dotnet add package Glacier.Plot
```

```csharp
using Glacier.Plot.Core;
using Glacier.Plot.Figures;
using Glacier.Plot.Interop;
using Glacier.Polaris;

var df = DataFrame.ReadParquet("telemetry_10m.parquet");

using var fig = new Figure { Title = "Sensor Telemetry", Theme = PlotTheme.Dark };
fig.XAxis.Label = "Timestamp (s)";
fig.YAxis.Label = "Voltage (V)";

fig.PlotLine(df.GetColumn("Timestamp"), df.GetColumn("Voltage"), label: "Sensor Voltage", color: Colors.Cyan);
fig.SavePng("output_4k.png", width: 3840, height: 2160);
fig.SaveJpeg("output.jpg", width: 1920, height: 1080, quality: 90);
fig.SaveWebp("output.webp", width: 1920, height: 1080);
fig.SaveSvg("output_vector.svg", width: 1920, height: 1080);
```

## Key Capabilities

| Area | What It Covers | Execution Edge |
| :--- | :--- | :--- |
| **Core & Domain Plottables** | `SignalPlot` (`UpdateData`), `ScatterPlot`, `BarPlot`, `HistogramPlot`, `HeatmapPlot`, `StreamingLinePlot`, `OhlcPlot`, `CandlestickPlot`, `ContourPlot`, `Surface3DPlot` | Pooled `VectorPath` geometry, zero-alloc steady-state updates, Marching Squares contours, and shaded 3D surfaces |
| **Interactive Viewport** | Monotonic `Figure.Version`, `Pan`, cursor-anchored `ZoomAt`, `ResetZoom`, `HitTest`, `HitTestAll`, `RemovePlottable` | Fast hit-testing via `IHitTestablePlottable` and zero-waste dirty-frame skipping |
| **Decimation & Multi-GPU** | `LttbKernels`, `MinMaxKernels`, `GpuPlotAccelerator`, `GpuStatsAccelerator` | AVX-512/AVX2/ARM64 NEON SIMD plus NVIDIA CUDA, AMD ROCm/HIP (`glacier_plot_kernels.hsaco`), Vulkan 1.3, and Apple Metal 4 (`MetalPlotContext`, `GpuTarget`) |
| **Statistical Grammar** | `Chart.FromDataFrame(df)`, `Encode`, `FacetGrid`, `GeomViolin`, box/boxen, 1D/2D KDE | Zero-copy `Polaris` (`PlotOhlc`, `PlotCandlestick`) and `Tensor<float>` (`PlotContour`, `PlotSurface3D`) interop |
| **Outputs & Runtime** | `.NET 10` (`IsAotCompatible=true`, `EnableTrimAnalyzer`, `EnableAotAnalyzer`), PNG, JPEG, lossless WebP, `Glacier.Graphics.Svg`, `TileComputePlotCanvas` | Pure managed exports and `VectorCommandBuffer` / `GpuTileComputeRasterizer` integration with zero reflection |

## Benchmarks (`v2.1.0`)

Measured on Windows 11 (`.NET 10` Release x64, `AMD Ryzen AI 9 HX 370`, `NVIDIA GeForce RTX 4060 Laptop GPU`, `AMD Radeon 890M`) and macOS 27.3 (`Apple M6` 12C ARM64 NEON, Metal 4 `Apple11`, `32 GiB` UMA):

| Benchmark | Workload | Latency | Throughput / Output | Backend |
| :--- | :--- | ---: | ---: | :--- |
| `LttbKernels.DownsampleUniform` | 10M -> 1,920 px | 2.461 ms | 4,063.4 M pts/s | CPU SIMD (Zen 5 AVX-512) |
| `MinMaxKernels.DownsampleUniform` | 10M -> 1,920 px | 1.685 ms | 5,935.5 M pts/s | CPU SIMD (Zen 5 AVX-512) |
| `minmax_decimate_fp32` | 1M -> 2,000 px | **0.292 ms** | **3,421.14 M pts/s** (`27.37 GB/s`) | Apple M6 Metal 4 (`Apple11`) |
| `lttb_bucket_averages_fp32` | 1M -> 2,000 buckets | **0.299 ms** | **3,342.80 M pts/s** (`26.74 GB/s`) | Apple M6 Metal 4 (`Apple11`) |
| `transform_coords_fp32` | 1M pts | **0.473 ms** | **2,116.40 M pts/s** (`33.86 GB/s`) | Apple M6 Metal 4 (`Apple11`) |
| `GpuPlotAccelerator.MinMaxDownsample` | 1M -> 2,000 px | 0.800 ms | 1,250.6 M pts/s | RTX 4060 CUDA |
| `GpuPlotAccelerator.MinMaxDownsample` | 1M -> 2,000 px | 0.816 ms | 1,225.8 M pts/s | Radeon 890M HIP |
| `GpuPlotAccelerator.MinMaxDownsample` | 1M -> 2,000 px | 0.971 ms | 1,030.0 M pts/s | Vulkan SPIR-V 1.3 |
| `kde_evaluate_fp32` | 10k x 512 grid | **0.599 ms** | **8,544.73 M evals/s** | Apple M6 Metal 4 (`Apple11`) |
| `EvaluateKde` (CPU SIMD) | 100k x 200 grid | **1.40 ms** | — | Apple M6 ARM64 NEON |
| `GpuStatsAccelerator.EvaluateKde` | 100k x 256 grid | 2.254 ms | 11,358.0 M evals/s | RTX 4060 CUDA |
| `SignalPlot.UpdateData` | 100k floats | 0.007 ms/op | 0 B alloc/op | In-place Span |
| `OhlcPlot` -> PNG / JPEG / WebP | 250 bars, 1280x720 | 9.56 / 30.02 / 39.30 ms | 140.9 / 98.5 / 49.9 KB | Glacier.Graphics 2.1 |

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — run the 10M-point demo and plot your first `DataFrame`
- [User Manual](docs/manual.md) — `Figure` (`Version`, `Pan`/`ZoomAt`/`HitTest`), financial/contour/3D plottables, multi-GPU offload, and `Chart`
- [Architecture](docs/architecture.md) — span pipeline, shared `GpuPlotContext` (CUDA/HIP/Vulkan/Metal 4), `TileComputePlotCanvas`, and SIMD kernels
- [Upgrade Plan (`v2.0.0`)](docs/V2_UPGRADE_PLAN.md), [Benchmarks](docs/benchmarks.md), and [Changelog](CHANGELOG.md) — full hardware telemetry and release history (`v1.2.1`–`v2.1.0`)
- [Sample Demo](samples/Glacier.Plot.Demo/Program.cs) — runnable 10M-point telemetry, heatmap, and streaming console app

## Part of the Glacier Ecosystem

`Glacier.Plot` serves as the charting layer across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem), reading live columns and rendering surfaces directly in-process:

- [Glacier.Graphics](https://github.com/ian-cowley/Glacier.Graphics) — pure managed vector rasterizer and PNG/SVG backend
- [Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris) — zero-copy columnar `DataFrame` source for `PolarisPlotExtensions`
- [Glacier.Desktop](https://github.com/ian-cowley/Glacier.Desktop) — embeds interactive `PlotCanvas` figures inside native desktop windows
- [Glacier.Notebook](https://github.com/ian-cowley/Glacier.Notebook) — renders `Figure` outputs inline as crisp SVG cells

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
