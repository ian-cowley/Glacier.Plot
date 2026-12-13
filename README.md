![Glacier.Plot Banner](assets/banner.jpg)

# Glacier.Plot

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet](https://img.shields.io/nuget/v/Glacier.Plot.svg)](https://www.nuget.org/packages/Glacier.Plot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

If you plot telemetry, training curves, or multi-million-row sensor streams in .NET, `Glacier.Plot` renders publication-ready PNG and SVG charts directly on top of `Glacier.Graphics` without calling into Python or native C++ plotting libraries.

Under the hood, `Figure` and `Chart` read contiguous spans straight from `Glacier.Polaris` columns and `Glacier.Tensor` buffers, downsample oversized series with AVX-512/AVX2 LTTB and Min-Max kernels or NVIDIA CUDA PTX streams, and feed lock-free ring buffers into live desktop or notebook views.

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
fig.SaveSvg("output_vector.svg", width: 1920, height: 1080);
```

## Key Capabilities

| Area | What It Covers | Execution Edge |
| :--- | :--- | :--- |
| **Core Plottables** | `SignalPlot`, `ScatterPlot`, `BarPlot`, `HistogramPlot`, `HeatmapPlot`, `StreamingLinePlot` | Pooled `VectorPath` geometry and cacheline-padded SPSC streaming |
| **Decimation & GPU** | `LttbKernels`, `MinMaxKernels`, `GpuPlotAccelerator`, `GpuStatsAccelerator` | AVX-512/AVX2 SIMD or NVIDIA CUDA (`GpuTarget.Auto`, CPU fallback on AMD/Intel) |
| **Statistical Grammar** | `Chart.FromDataFrame(df)`, `Encode`, `FacetGrid`, `GeomViolin`, box/boxen, 1D/2D KDE | Zero-copy `Polaris` and `Tensor<float>` interop |
| **Outputs & Runtime** | `.NET 10` (`IsAotCompatible=true`), `CpuGraphicsCanvas`, `SvgGraphicsCanvas` | Crisp 4K PNG raster and vector SVG exports with zero external native binaries |

## Benchmarks

Measured on Windows 11 (`.NET 10.0.15` Release x64, `AMD Ryzen AI 9 HX 370`, `NVIDIA GeForce RTX 4060 Laptop GPU`):

| Benchmark | Workload | Latency | Throughput | Backend |
| :--- | :--- | ---: | ---: | :--- |
| `LttbKernels.DownsampleUniform` | 100k -> 1,920 px | 0.102 ms | 982.7 M pts/s | CPU SIMD |
| `LttbKernels.DownsampleUniform` | 10M -> 1,920 px | 2.558 ms | 3,909.8 M pts/s | CPU SIMD |
| `MinMaxKernels.DownsampleUniform` | 10M -> 1,920 px | 1.756 ms | 5,693.5 M pts/s | CPU SIMD |
| `GpuPlotAccelerator.MinMaxDownsample` | 1M -> 2,000 px | 0.796 ms | 1,255.5 M pts/s | RTX 4060 CUDA |

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — run the 10M-point demo and plot your first `DataFrame`
- [User Manual](docs/manual.md) — `Figure`, plottables, decimation kernels, CUDA offload, and grammar-of-graphics `Chart`
- [Architecture](docs/architecture.md) — span pipeline, shared `CudaPlotContext`, SIMD kernels, and `StreamingLinePlot`
- [Benchmarks](docs/benchmarks.md) and [Changelog](CHANGELOG.md) — full hardware telemetry and release history (`v1.2.1`–`v1.2.5`)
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
