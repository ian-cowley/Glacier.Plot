# Glacier.Plot v2.0.0 Upgrade Plan

**Branch:** `feat/v2-major-upgrade` (off `main`)  
**Current Version:** `1.2.5` -> **Target Version:** `2.0.0`  
**Core Dependency Upgrades:** `Glacier.Gpu` `1.5.0` -> `2.0.0`, `Glacier.Graphics` `1.3.0` -> `2.0.0`, `Glacier.Tensor` `1.4.1` -> `2.0.0` (`Glacier.Polaris` aligned at `1.2.7`)  
**Compatibility Contract:** 100% backward compatible with all `v1.2.5` public APIs across `.NET 10+` (`net10.0`), `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, `TreatWarningsAsErrors=true`, zero `System.Reflection` in `src/`, and offline build/test parity (`-p:NuGetAudit=false`).

---

## 1. Current State Audit (`v1.2.5`)

Baseline verification on `main` (`@verifier` report `#106`):
- `dotnet test Glacier.Plot.slnx -c Release -p:NuGetAudit=false`: **71 passed**, 0 failed, 0 skipped (`0` warnings).
- `python ..\scripts\security_check.py Glacier.Plot`: **80 files**, 0 findings (exit `0`).
- Zero `System.Reflection`, `NotImplementedException`, `TODO`, or `FIXME` in `src/`.

An inspection of `src/Glacier.Plot/`, `tests/Glacier.Plot.Tests/`, `benchmarks/Glacier.Plot.Benchmarks/`, `samples/Glacier.Plot.Demo/`, `Directory.Packages.props`, and `.github/workflows/publish-nuget.yml` identified the following gaps relative to Layer 0/1 v2.0.0 dependencies and Wave 2 requirements:

1. **Package & AOT Analyzer Configuration (`Directory.Packages.props`, `Glacier.Plot.csproj`):**
   - `Directory.Packages.props` pins `Glacier.Gpu` (`1.5.0`), `Glacier.Graphics` (`1.3.0`), and `Glacier.Tensor` (`1.4.1`).
   - `Glacier.Plot.csproj` sets `<IsAotCompatible>true</IsAotCompatible>`, but does not explicitly enable `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>`.
   - `.github/workflows/publish-nuget.yml` does not pass `--filter "Hardware!=Gpu"` when running tests on GPU-less GitHub Actions runners (`ubuntu-latest` / `windows-latest`).
2. **CUDA-Only GPU Backend (`Compute/CudaPlotContext.cs`, `Compute/GpuPlotAccelerator.cs`, `Statistical/Compute/GpuStatsAccelerator.cs`):**
   - `CudaPlotContext` uses raw `CuDriver.MemAlloc` / `CuDriver.MemFree` / `CuDriver.StreamCreate` instead of `Glacier.Gpu 2.0.0` unified primitives (`GpuBuffer<T>`, `PinnedHostBuffer<T>`, `GpuBufferPool<T>`, `DeviceSync`, `HsacoBundle`, `AmdRdnaEngine`, `VulkanEngine`).
   - `GpuPlotAccelerator.IsAmdAvailable` and `GpuStatsAccelerator.IsAmdAvailable` are hardcoded `false`, `GpuTarget.Amd` throws `PlatformNotSupportedException`, and `GpuTarget` has no `Vulkan` target.
3. **Under-Integrated `Glacier.Graphics 2.0.0` Pipeline (`Rendering/SvgGraphicsCanvas.cs`, `Figures/Figure.cs`, `Interop/GlacierGraphicsPlotExtensions.cs`):**
   - `Glacier.Plot.Rendering.SvgGraphicsCanvas` maintains its own standalone SVG builder instead of delegating to `Glacier.Graphics.Svg.SvgGraphicsCanvas` introduced in `Glacier.Graphics 2.0.0`.
   - `Figure` only exports PNG and SVG; `Glacier.Graphics 2.0.0` `JpegEncoder`, lossless `WebpEncoder`, and `VectorCommandBuffer` / `GpuTileComputeRasterizer` (`IGpuVectorRasterizerBackend`) are not yet exposed.
4. **Static Figure Versioning, Immutable `SignalPlot` Data, and Missing Interactive / Domain Charts:**
   - `Figure` lacks a monotonic `Version` counter for dirty-frame skipping in downstream hosts (`Glacier.Desktop` `PlotCanvas`).
   - `SignalPlot` has no in-place `UpdateData` methods, forcing new `SignalPlot` allocations on live updates.
   - `Figure` and `Axis` lack cursor-centered `ZoomAt`, pixel-delta `Pan`, `ResetZoom`, and spatial `HitTest` / `HitTestAll` point inspection.
   - Financial OHLC/candlestick charts, 2D scalar contour charts, and 3D surface charts are absent.

---

## 2. Target Architecture & Implementation Plan (`v2.0.0`)

### 2.1 Package, Analyzer & CI Alignment
- **`Directory.Packages.props`:**
  - Bump `Glacier.Gpu` to `2.0.0`, `Glacier.Graphics` to `2.0.0`, and `Glacier.Tensor` to `2.0.0` (retaining `Glacier.Polaris` `1.2.7`).
- **`src/Glacier.Plot/Glacier.Plot.csproj`:**
  - Bump `<Version>2.0.0</Version>`, update `<PackageReleaseNotes>` and `<Description>`.
  - Add `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>`.
  - Embed multi-architecture AMD ROCm/HIP Code Object V5 resource `<EmbeddedResource Include="Kernels\glacier_plot_kernels.hsaco" />`.
- **`.github/workflows/publish-nuget.yml`:**
  - Add `--filter "Hardware!=Gpu"` to the CI test step so GPU-less GitHub runners cleanly skip `[Trait("Hardware", "Gpu")]` hardware-verification tests while still compiling and running all CPU/SIMD/rendering/chart/API tests.

---

### 2.2 Multi-Backend GPU Acceleration (`Glacier.Gpu 2.0.0`)

Preserve every `v1.2.5` signature on `GpuPlotAccelerator`, `GpuStatsAccelerator`, `MinMaxKernels`, `KdeKernels`, and `CoordinateConverter` while extending GPU execution across **NVIDIA CUDA**, **AMD ROCm/HIP**, and **Universal Vulkan 1.3 Compute**:

1. **`Core/GpuTarget.cs`:**
   - Preserve `Auto = 0`, `Cpu = 1`, `Nvidia = 2`, `Amd = 3`, and add `Vulkan = 4`.
2. **Unified `Compute/GpuPlotContext.cs` (retaining `CudaPlotContext` internal compatibility surface for existing tests):**
   - Replace raw CUDA `MemAlloc`/`MemFree` slot management with `Glacier.Gpu.Common` primitives:
     - `GpuBuffer<float>` (`Allocate` / `AllocateHip` / `AllocateVulkan`, `CopyFromHost`, `CopyToHost`)
     - `PinnedHostBuffer<float>` (`AllocateOptimal` / `AllocateCuda` for fast DMA staging)
     - `GpuBufferPool<float>` (power-of-two buffer pooling per active engine/backend, bounded and deterministically disposed on `ReleaseGpuResources()` / `ProcessExit`)
     - `DeviceSync` (`SynchronizeCuda`, `SynchronizeHip` via `hipDeviceSynchronize`, `SynchronizeVulkan`, `WaitForBuffer<float>`)
   - **NVIDIA CUDA Backend:** Uses normalized PTX modules (`GpuPlotKernels`, `GpuStatsKernels`) via `KernelCompiler.NormalizePtxDirectives`, `CuDriver`, `GpuBuffer<float>`, `PinnedHostBuffer<float>`, and `DeviceSync.SynchronizeCuda`.
   - **AMD ROCm/HIP Backend (`Kernels/glacier_plot_kernels.hip` -> `Kernels/glacier_plot_kernels.hsaco`):**
     - Compiled offline with `hipcc --genco -O3 -mcode-object-version=5` targeting Wave32 RDNA (`gfx1100`, `gfx1150`, `gfx1200`, `gfx1201`) and Wave64 CDNA (`gfx90a`, `gfx942`, `gfx950`).
     - Wave32/Wave64-portable kernels (`plot_minmax_decimate_fp32`, `plot_transform_coords_fp32`, `plot_lttb_bucket_averages_fp32`, `statsviz_kde_evaluate_fp32`, `statsviz_kde2d_evaluate_fp32`).
     - Loaded and validated via `AmdRdnaEngine` + `HsacoBundle.ValidateCov5` / `LoadModuleForCurrentArch`, allocated via `GpuBuffer<float>.AllocateHip` / `GpuBufferPool<float>`, and synchronized via `DeviceSync.SynchronizeHip`.
     - If HIP is unavailable on an AMD host, `GpuTarget.Amd` can route to an AMD hardware `VulkanEngine` (`VendorId == 0x1002`), or throw `PlatformNotSupportedException` when no AMD GPU backend is present.
   - **Universal Vulkan 1.3 Compute Backend (`Compute/VulkanPlotShaders.cs`):**
     - Embedded SPIR-V 1.3 compute shader binaries (`uint[]` constants, zero runtime shader-compiler dependency, validated with `spirv-val`) for all 5 plot/stats kernels (`plot_minmax_decimate_fp32`, `plot_transform_coords_fp32`, `plot_lttb_bucket_averages_fp32`, `statsviz_kde_evaluate_fp32`, `statsviz_kde2d_evaluate_fp32`).
     - Executed via hardware `VulkanEngine` (filtering out software/CPU Vulkan ICD adapters such as SwiftShader/llvmpipe so availability checks remain honest), `VulkanComputePipeline`, `GpuBuffer<float>.AllocateVulkan`, `GpuBufferPool<float>`, and `DeviceSync.SynchronizeVulkan`.
3. **Honest GPU Execution & Availability (`GpuPlotAccelerator` & `GpuStatsAccelerator`):**
   - Expose `IsNvidiaAvailable`, `IsAmdAvailable`, `IsVulkanAvailable`, and `IsGpuAvailable` (`IsNvidiaAvailable || IsAmdAvailable || IsVulkanAvailable`).
   - **Strict No-Silent-CPU-Fallback Contract:** Explicit `GpuTarget.Nvidia`, `GpuTarget.Amd`, or `GpuTarget.Vulkan` MUST throw `PlatformNotSupportedException` if that backend is unavailable or `InvalidOperationException` if execution fails (including test-simulation fault scopes). Never fall back to CPU under an explicit GPU target.
   - **`GpuTarget.Auto` Routing:** Dispatches large inputs (`>= 32,768` points/work-items, `>= 65,536` for transform/bucket averages) in priority order: NVIDIA CUDA -> AMD HIP -> Hardware Vulkan -> multi-threaded AVX-512 / AVX2 / AdvSimd CPU SIMD.

---

### 2.3 `Glacier.Graphics 2.0.0` Integration

1. **`Rendering/SvgGraphicsCanvas.cs`:**
   - Preserve the public `Glacier.Plot.Rendering.SvgGraphicsCanvas` class, constructors, `Width`, `Height`, `IGraphicsCanvas` methods, `ToString()`, `SaveTo(Stream)`, and rotated Y-axis label support (`DrawTextRotated`) for 100% compatibility with existing callers (`Glacier.Notebook` `RichOutputFormatter` and `FigureRenderingTests`).
   - Back `SvgGraphicsCanvas` with `Glacier.Graphics.Svg.SvgGraphicsCanvas` (`SvgExportOptions`) for path, fill, clip, save/restore, text, and PNG image serialization, adding rotated `<text transform="rotate(...)">` emission cleanly so all SVG exports benefit from `Glacier.Graphics 2.0.0` while emitting strictly well-formed XML.
2. **JPEG & Lossless WebP Exports (`Figures/Figure.cs`, `Interop/GlacierGraphicsPlotExtensions.cs`):**
   - Add `RenderGlacierJpeg(int width = 1280, int height = 720, int quality = 90, JpegSubsampling subsampling = JpegSubsampling.YCbCr420)`, `RenderGlacierJpeg(Stream, ...)`, and `SaveJpeg(...)` using `Glacier.Graphics.Codecs.Jpeg.JpegEncoder`.
   - Add `RenderGlacierWebp(int width = 1280, int height = 720, WebpEncodeOptions? options = null)`, `RenderGlacierWebp(Stream, ...)`, and `SaveWebp(...)` using `Glacier.Graphics.Codecs.Webp.WebpEncoder`.
   - Expose matching extension methods on `GlacierGraphicsPlotExtensions` (`RenderGlacierJpeg`, `SaveGlacierJpeg`, `RenderGlacierWebp`, `SaveGlacierWebp`).
3. **Tile-Compute Vector Rasterization Bridge (`Rendering/TileComputePlotCanvas.cs`, `Figures/Figure.cs`):**
   - Implement a `TileComputePlotCanvas : IGraphicsCanvas` adapter that records figure `Clear`, `FillPath`, `DrawPath`, `ClipPath`, `Save`, `Restore` commands into `Glacier.Graphics.Compute.VectorCommandBuffer` and renders text/images consistently, then dispatches via `GpuTileComputeRasterizer.Render(..., backend ?? CpuTileComputeBackend.Instance)` onto a `LinearFramebuffer`.
   - Add `Figure.RenderWithTileCompute(LinearFramebuffer fb, IGpuVectorRasterizerBackend? backend = null)` and `Figure.RenderWithTileCompute(int width = 1280, int height = 720, IGpuVectorRasterizerBackend? backend = null)` so callers can plug in custom hardware `IGpuVectorRasterizerBackend` implementations without hiding backend errors.

---

### 2.4 Monotonic `Figure.Version`, In-Place `SignalPlot.UpdateData` & Interactive Pan/Zoom/Hit-Testing

1. **Monotonic `Figure.Version` (`Figures/Figure.cs`, `Core/Axis.cs`):**
   - Add `public long Version => Volatile.Read(ref _version);` (using `Interlocked.Increment(ref _version)` on every mutation).
   - Wire `Axis` change notifications (`AttachOwner` / `Action? OnChanged`) so changing `XAxis`/`YAxis` properties (`Label`, `Min`, `Max`, `AutoScale`, `ShowGrid`, `ShowTicks`, `SetLimits`, `Zoom`, `Pan`) automatically increments `Figure.Version`.
   - Increment `Figure.Version` on `Title`, `Theme`, `ShowLegend`, `LegendPosition` setters, `Plot*`, `AddPlottable`, `RemovePlottable`, `Clear`, `Pan`, `ZoomAt`, `ResetZoom`, and attached plottable data mutations (`SignalPlot.UpdateData`, `StreamingLinePlot.Append`/`Clear`, `OhlcPlot.UpdateData`, `CandlestickPlot.UpdateData`).
   - Add `public bool RemovePlottable(IPlottable plottable)` on `Figure` cleanly detaching owner hooks.
2. **In-Place `SignalPlot.UpdateData` (`Plottables/SignalPlot.cs`):**
   - Keep all existing `v1.2.5` constructors and semantics untouched.
   - Add zero/low-allocation in-place data replacement overloads:
     - `public void UpdateData(ReadOnlyMemory<float> y, float? xStart = null, float? xStep = null)`
     - `public void UpdateData(ReadOnlyMemory<float> x, ReadOnlyMemory<float> y)`
     - `public void UpdateData(ReadOnlySpan<float> y, float? xStart = null, float? xStep = null)` (reuses an internal resizable `float[]` capacity buffer when `y.Length <= _ownedYBuffer.Length` so steady-state streaming updates allocate 0 bytes on the managed heap!)
     - `public void UpdateData(ReadOnlySpan<float> x, ReadOnlySpan<float> y)` (reuses internal capacity buffers for X and Y)
   - Invalidates `_cachedLimits = AxisLimits.Empty` and invokes the owning `Figure` version-bump callback.
3. **Interactive Pan, Zoom & Hit-Testing (`Core/HitTestResult.cs`, `Plottables/IHitTestablePlottable.cs`, `Figures/Figure.cs`):**
   - `public readonly record struct HitTestResult(IPlottable Plottable, int PointIndex, float DataX, float DataY, float PixelX, float PixelY, float DistancePixels, string? Label = null);`
   - `public interface IHitTestablePlottable` with `bool TryHitTest(float pixelX, float pixelY, in CoordinateConverter converter, float maxRadiusPixels, out HitTestResult result);` (non-breaking optional capability interface separate from `IPlottable`).
   - Implement `IHitTestablePlottable` on `SignalPlot`, `ScatterPlot`, `BarPlot`, `StreamingLinePlot`, `OhlcPlot`, and `CandlestickPlot` (with fast binary-search windowing on uniform `SignalPlot` and monotonic X series).
   - Add on `Figure`:
     - `Pan(float deltaPixelsX, float deltaPixelsY, PlotDimensions dims)` & `(float deltaPixelsX, float deltaPixelsY, int width = 1280, int height = 720)` (materializes `ComputeEffectiveLimits()` first if axes are in `AutoScale` mode, then shifts `XAxis`/`YAxis` in data units).
     - `ZoomAt(float pixelX, float pixelY, double zoomFactor, PlotDimensions dims)` & `(float pixelX, float pixelY, double zoomFactor, int width = 1280, int height = 720)` (anchors the data point under `(pixelX, pixelY)` invariant while zooming both axes).
     - `ResetZoom()` (restores `XAxis.AutoScale = true; YAxis.AutoScale = true;` and bumps `Version`).
     - `HitTest(float pixelX, float pixelY, PlotDimensions dims, float maxRadiusPixels = 16f)` & `(..., int width = 1280, int height = 720, ...)` returning `HitTestResult?` (closest hit within radius).
     - `HitTestAll(float pixelX, float pixelY, PlotDimensions dims, float maxRadiusPixels = 16f)` & `(..., int width = 1280, int height = 720, ...)` returning sorted `IReadOnlyList<HitTestResult>`.

---

### 2.5 Financial OHLC / Candlestick, 2D Contour & 3D Surface Charts

1. **OHLC & Candlestick Plottables (`Plottables/OhlcPlot.cs`, `Plottables/CandlestickPlot.cs`):**
   - `public readonly record struct OhlcBar(float X, float Open, float High, float Low, float Close);`
   - `OhlcPlot` and `CandlestickPlot` implementing `IPlottable`, `IHitTestablePlottable`, `IDisposable`:
     - Support both `ReadOnlySpan<OhlcBar>` and parallel `ReadOnlySpan<float>` / `ReadOnlyMemory<float>` (`x, open, high, low, close`) constructors plus `UpdateData(...)`.
     - Configurable `BullishColor` (default `Colors.Emerald`), `BearishColor` (default `Colors.Crimson`), `CandleWidth` (auto-computed from spacing or explicit), `HollowBullish` option.
     - Batched `VectorPath` rendering (`_bullFillPath`, `_bearFillPath`, `_bullStrokePath`, `_bearStrokePath`) for crisp raster and SVG vector output.
   - `Figure.PlotOhlc(...)` and `Figure.PlotCandlestick(...)`, plus `PolarisPlotExtensions.PlotCandlestick(DataFrame, ...)` / `PlotOhlc(DataFrame, ...)`.
2. **2D Contour Plot (`Plottables/ContourPlot.cs`):**
   - Evaluates Marching Squares iso-lines over a row-major `rows x cols` scalar grid `(xMin..xMax, yMin..yMax)` across either `int levelCount` uniform levels or explicit `ReadOnlySpan<float> levels`.
   - Supports `ColorMap`, `FillBands` (interpolated filled iso-bands or grid cell fill under contour lines), `ShowLines`, `ShowLabels`, and `Tensor<float>` / `ReadOnlySpan<float>` inputs.
   - `Figure.PlotContour(...)` and `TensorPlotExtensions.PlotContour(...)`.
3. **3D Surface Plot (`Plottables/Surface3DPlot.cs`):**
   - Renders a 3D height surface `Z[rows, cols]` (`rows x cols` grid over `xMin..xMax`, `yMin..yMax`) via orthographic/perspective 3D-to-2D projection onto any `IGraphicsCanvas`:
     - Configurable `AzimuthDegrees` (default `-40f`), `ElevationDegrees` (default `30f`), `Zoom` (default `1.0f`), `ColorMap`, `ShowWireframe`, `ShowAxesBox`, `LightDirection`.
     - Computes per-quad depth, sorts back-to-front (painter's algorithm) using reusable scratch arrays, applies Lambertian surface normal shading modulated by `ColorMap`, and renders crisp shaded quads + optional wireframe grid + projected 3D bounding box.
   - `Figure.PlotSurface3D(...)` and `TensorPlotExtensions.PlotSurface3D(...)`.

---

## 3. Verification, Benchmarks & Documentation Plan

1. **CI-Safe CPU/Rendering/Chart Tests (`--filter "Hardware!=Gpu"`):**
   - `V2UpgradeTests.cs`:
     - `Figure.Version` monotonic increment checks across `Title`, `Theme`, `Axis` (`Pan`/`Zoom`/`SetLimits`), `Plot*`, `RemovePlottable`, `Clear`, `SignalPlot.UpdateData`, `StreamingLinePlot.Append`.
     - `SignalPlot.UpdateData` zero/low-allocation steady-state verification, limit recomputation, and render parity.
     - Interactive `Figure.Pan`, `Figure.ZoomAt` (cursor data-coordinate invariance), `Figure.ResetZoom`, `Figure.HitTest` / `HitTestAll` across `SignalPlot`, `ScatterPlot`, `BarPlot`, `CandlestickPlot`, `OhlcPlot`.
     - `OhlcPlot`, `CandlestickPlot`, `ContourPlot` (Marching Squares saddle/radial symmetry checks), `Surface3DPlot` (depth-sorted projection & wireframe) rendering to PNG, SVG, JPEG, WebP, and `TileComputePlotCanvas`.
     - `SvgGraphicsCanvas` (`Glacier.Graphics.Svg.SvgGraphicsCanvas` integration) well-formed XML + rotated Y-axis label parity, `JpegEncoder` / `WebpEncoder` magic-header & round-trip checks, `CpuTileComputeBackend.IsHardwareAccelerated == false` honesty check.
     - `Glacier.Tensor 2.0.0` (`PlotContour`, `PlotSurface3D`, `PlotHeatmap`, `PlotLine`) and `Glacier.Polaris` (`PlotCandlestick`, `PlotOhlc`) interop tests.
2. **Hardware GPU Tests (`[Trait("Hardware", "Gpu")]`):**
   - Verify CUDA (`GpuTarget.Nvidia`), AMD ROCm/HIP (`GpuTarget.Amd` on Radeon 890M `gfx1150` COv5 `.hsaco`), and Vulkan 1.3 (`GpuTarget.Vulkan`) numerical parity against CPU SIMD across all 5 kernels (`MinMaxDownsample`, `TransformCoordinates`, `ComputeBucketAverages`, `EvaluateKde`, `EvaluateKde2D`).
   - Verify honest GPU exception contracts (`PlatformNotSupportedException` when backend unavailable, `InvalidOperationException` under simulated kernel failure) and clean `ReleaseGpuResources()` / concurrent lifecycle stability.
3. **Native AOT & Security Gate:**
   - `dotnet publish samples/Glacier.Plot.Demo/Glacier.Plot.Demo.csproj -c Release -r win-x64 -p:PublishAot=true ...` with `0` Glacier IL/trim/AOT warnings and clean smoke-test execution (`--headless`).
   - `python ..\scripts\security_check.py .` exit `0`.
   - Zero occurrences of `System.Reflection` in `src/` and strictly understated, technical terminology across the repository.
4. **Benchmarks & Documentation:**
   - Run `benchmarks/Glacier.Plot.Benchmarks` in `Release` (`--v2`) covering CPU SIMD, NVIDIA CUDA, AMD HIP, Vulkan, `SignalPlot.UpdateData`, and chart exports.
   - Update `README.md`, `CHANGELOG.md`, `docs/V2_UPGRADE_PLAN.md`, `docs/benchmarks.md`, `docs/architecture.md`, `docs/manual.md`, and `docs/tutorials/01_getting_started.md`.

---

## 4. Verification Summary (`v2.0.0` Completed)

- **Build & Analyzers:** `dotnet build Glacier.Plot.slnx -c Release -p:NuGetAudit=false -m:1` passed with `0` warnings and `0` errors (`IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, `TreatWarningsAsErrors=true`; `Glacier.Gpu`/`Glacier.Graphics`/`Glacier.Tensor` `2.0.0`).
- **Full Hardware Test Suite:** `dotnet test Glacier.Plot.slnx -c Release --no-build -p:NuGetAudit=false` -> **78 passed**, `0` failed, `0` skipped (`8 s`), covering CPU SIMD, NVIDIA CUDA, AMD ROCm/HIP (`glacier_plot_kernels.hsaco`), Vulkan 1.3 SPIR-V (`VulkanPlotShaders`), `Figure.Version`, `SignalPlot.UpdateData`, `Pan`/`ZoomAt`/`HitTest`, OHLC/Candlestick/Contour/Surface3D, SVG/JPEG/WebP/`TileComputePlotCanvas`, and Polaris/Tensor interop.
- **CI-Safe Filter (`--filter "Hardware!=Gpu"`):** `63` passed, `0` failed, `0` skipped (`488 ms`).
- **Native AOT Smoke Test:** `samples/Glacier.Plot.Demo` published with `PublishAot=true` (`0` `Glacier.*` trim/AOT warnings; 1 transitive `SharpGen.Runtime.dll` `IL2104`) and `Glacier.Plot.Demo.exe --headless` exited `0`.
- **Benchmarks (`Glacier.Plot.Benchmarks.exe --v2`):** Measured CPU SIMD (`10M` LTTB `2.461 ms`, `10M` MinMax `1.685 ms`), multi-backend `1M -> 2k` `MinMaxDownsample` (`Cpu 0.444 ms`, `Nvidia 0.800 ms`, `Amd 0.816 ms`, `Vulkan 0.971 ms`), `100k x 256` `EvaluateKde` (`Cpu 1.248 ms`, `Nvidia 2.254 ms`, `Vulkan 3.655 ms`, `Amd 5.192 ms`), zero-alloc `SignalPlot.UpdateData` (`0.007 ms/op`, `0 B alloc/op`), and OHLC/Contour/Surface3D/PNG/JPEG/WebP exports (`docs/benchmarks.md`).
