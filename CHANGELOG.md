# Changelog

All notable changes to `Glacier.Plot` are documented here.

## v2.1.0 (2026-12-21)

- **Apple Silicon Metal 4 Backend:** Added `MetalPlotContext.cs` and MSL plot/KDE kernels (`minmax_decimate`, `transform_coords`, `lttb_bucket_averages`, `kde_evaluate`), wired through `GpuPlotContext.cs`, `GpuPlotAccelerator.cs`, `GpuStatsAccelerator.cs`, and `GpuTarget.cs`, with `MetalPlotTests.cs`.
- **NuGet Dependency Bumps:** `Glacier.Gpu` `2.0.0 -> 2.1.0`, `Glacier.Graphics` `2.0.0 -> 2.1.0`, `Glacier.Polaris` `1.2.7 -> 1.2.11`, `Glacier.Tensor` `2.0.0 -> 2.1.0`.
- **Verified Apple M6 Benchmarks** (`MTLGPUFamilyApple11`, `macOS 27.3.0`, `.NET 10.0.16`, Release, `DOTNET_GCHeapHardLimit=0x200000000`):
  - `minmax_decimate_fp32` (`1M pts -> 2000 px`): `3,428.8 M pts/s` (`27.43 GB/s`, median `0.2917 ms`).
  - `transform_coords_fp32` (`1M pts`): `2,060.6 M pts/s` (`32.97 GB/s`, median `0.4853 ms`).
  - `lttb_bucket_averages_fp32` (`1M pts -> 2000 buckets`): `3,341.1 M pts/s` (`26.73 GB/s`, median `0.2993 ms`).
  - `kde_evaluate_fp32` (`10K samples x 512 grid`): `8,416.2 M evals/s` (median `0.6083 ms`).

## v2.0.0

- **Ecosystem v2.0.0 Dependency & AOT Alignment:** Bumped `Glacier.Gpu`, `Glacier.Graphics`, and `Glacier.Tensor` to `2.0.0` (`Glacier.Polaris` aligned at `1.2.7`), set `<Version>2.0.0</Version>`, enabled `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>`, `<EnableAotAnalyzer>true</EnableAotAnalyzer>`, and `<IsAotCompatible>true</IsAotCompatible>`, kept 100% `v1.x` public API compatibility and zero `System.Reflection` in `src/`, and added `--filter "Hardware!=Gpu"` to `.github/workflows/publish-nuget.yml`.
- **Multi-Backend GPU Compute (`GpuPlotContext` & `GpuTarget.Vulkan`):** Rebuilt GPU offload on `Glacier.Gpu 2.0.0` (`GpuBuffer<float>`, `PinnedHostBuffer<float>`, `GpuBufferPool<float>`, `DeviceSync`, `AmdRdnaEngine`, `HsacoBundle`, `VulkanEngine`) across NVIDIA CUDA (PTX), AMD ROCm/HIP (`glacier_plot_kernels.hsaco` Code Object v5 for RDNA `gfx1100`/`gfx1150`/`gfx1200`/`gfx1201` and CDNA `gfx90a`/`gfx942`/`gfx950`), and universal Vulkan 1.1–1.3+ SPIR-V (`VulkanPlotShaders`), with strict no-silent-CPU-fallback enforcement on explicit GPU targets (`PlatformNotSupportedException` / `InvalidOperationException`).
- **Glacier.Graphics 2.0.0 Integration:** Delegated `Glacier.Plot.Rendering.SvgGraphicsCanvas` to `Glacier.Graphics.Svg.SvgGraphicsCanvas` while keeping `ToString()`, `SaveTo(Stream)`, and rotated Y-axis labels; added `RenderGlacierJpeg` / `SaveJpeg`, lossless `RenderGlacierWebp` / `SaveWebp`, and `TileComputePlotCanvas` / `Figure.RenderWithTileCompute` bridging `VectorCommandBuffer` + `GpuTileComputeRasterizer`.
- **Interactive Viewport, Versioning & In-Place Signal Updates:** Added monotonic `Figure.Version`, `Figure.RemovePlottable`, zero-allocation steady-state `SignalPlot.UpdateData`, `Figure.Pan`, cursor-anchored `Figure.ZoomAt`, `Figure.ResetZoom`, and spatial `Figure.HitTest` / `Figure.HitTestAll` (`IHitTestablePlottable`, `HitTestResult`).
- **Financial, Contour & 3D Surface Charts:** Added `OhlcPlot`, `CandlestickPlot`, `OhlcBar`, `ContourPlot` (Marching Squares iso-contours), `Surface3DPlot` (depth-sorted Lambertian-shaded 3D surface mesh), plus `PolarisPlotExtensions` (`PlotOhlc`, `PlotCandlestick`) and `TensorPlotExtensions` (`PlotContour`, `PlotSurface3D`).

## v1.2.5

- Aligned `Glacier.Tensor` (`1.3.0`) package dependency.

## v1.2.4

- Aligned `Glacier.Tensor` (`1.2.0`) package dependency.

## v1.2.3

- Aligned `Glacier.Gpu` (`1.3.0`), `Glacier.Polaris` (`1.2.7`), and `Glacier.Tensor` (`1.1.4`) package dependencies.

## v1.2.2

- Updated ecosystem dependency alignment across `Glacier.Graphics`, `Glacier.Polaris`, `Glacier.Tensor`, and `Glacier.Gpu`.

## v1.2.1

- **Unified GPU Context (`CudaPlotContext` & `GpuTarget`):** Consolidated `GpuPlotAccelerator` and `GpuStatsAccelerator` onto a shared VRAM-capped CUDA context and stream pool with `KernelCompiler.NormalizePtxDirectives`, deterministic `ProcessExit` / `ReleaseGpuResources()` cleanup, and explicit `PlatformNotSupportedException` for unimplemented `GpuTarget.Amd` targets.
- **2D KDE & Vectorized Decimation:** Wired `GpuStatsAccelerator.EvaluateKde2D` and `KdeKernels.VectorizedKde2D`, vectorized `MinMaxKernels` in-register without redundant `IndexOf` rescans, and added `Vector512` / `Vector256` bucket averages and `SignalPlot` filled polygon envelopes.
- **Lock-Free SPSC Streaming & Zero-Copy Polaris:** Added 128-byte cacheline `PaddedCursor` sequence-stamped snapshots on `StreamingLinePlot`, pooled `VectorPath` instances across plottables and figures, zero-copy `Float32Series.Memory` interop, and rotated Y-axis titles.
- **Native AOT & Build Hygiene:** Enabled `<IsAotCompatible>true</IsAotCompatible>` and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`.
