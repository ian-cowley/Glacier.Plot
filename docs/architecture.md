# Glacier.Plot Architecture

`Glacier.Plot` (`v2.1.0`) reads contiguous spans from `DataFrame` columns, `Tensor<float>` buffers, or raw `float[]` slices, downsamples oversized series to pixel-width resolution across GPU compute backends or CPU SIMD, and draws batched `VectorPath` geometry onto `Glacier.Graphics 2.1.0` raster, SVG, tile-compute, JPEG, and WebP targets.

## 1. Rendering & Compute Pipeline

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Src["DataFrame Series / Tensor&lt;float&gt; / Spans"] --> Dec["Decimation &amp; Stats\nLttbKernels / MinMaxKernels / GpuPlotAccelerator"]
    Dec -- "GpuTarget.Nvidia" --> Cuda["CUDA PTX\n(CuDriver + GpuBufferPool)"]
    Dec -- "GpuTarget.Amd" --> Hip["AMD ROCm/HIP COv5\n(AmdRdnaEngine + HsacoBundle)"]
    Dec -- "GpuTarget.Vulkan" --> Vk["Vulkan 1.3 SPIR-V\n(VulkanEngine + VulkanPlotShaders)"]
    Dec -- "GpuTarget.Metal" --> Mtl["Apple Metal 4 MSL\n(MetalPlotContext + Shared UMA)"]
    Dec -- "CPU Fallback (Auto/Cpu)" --> Simd["AVX-512 / AVX2 / NEON Parallel Loops"]
    Cuda --> Path["Figure (Versioned) &amp; Plottables\nCoordinateConverter + Pooled VectorPath"]
    Hip --> Path
    Vk --> Path
    Mtl --> Path
    Simd --> Path
    Path --> Raster["CpuGraphicsCanvas -> PNG / JPEG / WebP"]
    Path --> Tile["TileComputePlotCanvas -> VectorCommandBuffer / GpuTileComputeRasterizer"]
    Path --> Svg["SvgGraphicsCanvas -> Glacier.Graphics.Svg"]
```

## 2. Key Design Invariants

- **Unified Multi-Backend GPU Context (`GpuPlotContext`, preserving `CudaPlotContext`):** `GpuPlotAccelerator` and `GpuStatsAccelerator` share pooled `GpuBuffer<float>`, `PinnedHostBuffer<float>`, `GpuBufferPool<float>`, and `DeviceSync` primitives from `Glacier.Gpu 2.1.0`. NVIDIA CUDA uses normalized PTX kernels, AMD ROCm/HIP executes embedded multi-arch COv5 `.hsaco` kernels (`glacier_plot_kernels.hsaco` for `gfx1100`/`gfx1150`/`gfx1200`/`gfx1201`/`gfx90a`/`gfx942`/`gfx950`), Vulkan 1.1–1.3+ executes embedded SPIR-V 1.3 shaders (`VulkanPlotShaders`) on hardware Vulkan adapters only, and Apple Silicon Metal 4 (`MetalPlotContext`) compiles MSL kernels over pooled `MTLResourceStorageModeShared` UMA buffers. Explicit `GpuTarget.Nvidia`, `GpuTarget.Amd`, `GpuTarget.Vulkan`, and `GpuTarget.Metal` never fall back silently to CPU (`PlatformNotSupportedException` / `InvalidOperationException`).
- **Glacier.Graphics 2.1.0 Targets:** `Glacier.Plot.Rendering.SvgGraphicsCanvas` delegates vector serialization to `Glacier.Graphics.Svg.SvgGraphicsCanvas` while keeping `ToString()`, `SaveTo(Stream)`, and rotated Y-axis labels. `Figure` supports PNG, JPEG (`JpegEncoder`), lossless WebP (`WebpEncoder`), and tile-compute command recording (`TileComputePlotCanvas` -> `VectorCommandBuffer` + `GpuTileComputeRasterizer`).
- **Monotonic Versioning & Zero-Alloc Updates:** `Figure.Version` increments atomically across figure styling, `Axis` limits/labels, plottable add/remove/clear, `SignalPlot.UpdateData`, `StreamingLinePlot.Append`, `OhlcPlot.UpdateData`, `CandlestickPlot.UpdateData`, `Pan`, `ZoomAt`, and `ResetZoom`. `SignalPlot.UpdateData(ReadOnlySpan<float>, ...)` reuses owned backing capacity with 0 heap allocations in steady state.
- **Interactive Spatial Queries (`IHitTestablePlottable`):** `Figure.HitTest` / `HitTestAll` query `SignalPlot`, `ScatterPlot`, `BarPlot`, `StreamingLinePlot`, `OhlcPlot`, and `CandlestickPlot` in pixel space alongside cursor-preserving `ZoomAt` and pixel-delta `Pan`.
- **Lock-Free SPSC Streaming (`StreamingLinePlot`):** Uses a 128-byte cacheline-padded `PaddedCursor` with sequence-stamped writes so telemetry producers append samples without blocking UI render frames.
