# Glacier.Plot User Manual

## 1. Figures, Axes, Versioning & Rendering (`Figure`)

`Figure` (`Glacier.Plot.Figures`) manages axes, themes, legends, monotonic dirty tracking (`Version`), interactive viewport state, and plottables, rendering directly into `Glacier.Graphics 2.0.0` targets (`CpuGraphicsCanvas`, `LinearFramebuffer`, `TileComputePlotCanvas`, and `SvgGraphicsCanvas`):

```csharp
using Glacier.Plot.Core;
using Glacier.Plot.Figures;

using var fig = new Figure
{
    Title = "Signal Diagnostics",
    Theme = PlotTheme.Dark,
    ShowLegend = true,
    LegendPosition = LegendLocation.TopRight
};
fig.XAxis.Label = "Time (ms)";
fig.YAxis.Label = "Amplitude";

var signal = fig.PlotLine(xArray, yArray, label: "Channel A", color: Colors.Cyan);
long versionBefore = fig.Version;

// In-place steady-state data update (zero heap allocations when capacity fits):
signal.UpdateData(updatedY.AsSpan(), xStart: 0f, xStep: 1f);
// fig.Version is now > versionBefore

fig.SavePng("chart.png", width: 1920, height: 1080);
fig.SaveJpeg("chart.jpg", width: 1920, height: 1080, quality: 90);
fig.SaveWebp("chart.webp", width: 1920, height: 1080);
fig.SaveSvg("chart.svg", width: 1920, height: 1080);
```

Supported plottables on `Figure`:
- `PlotLine(x, y, label, color)` / `PlotSignal(y, xStart, xStep, ...)` -> `SignalPlot` (with `UpdateData` overloads)
- `PlotScatter(x, y, label, color)` -> `ScatterPlot`
- `PlotBars(positionsOrCategories, values, ...)` -> `BarPlot`
- `PlotHistogram(values, bins, ...)` -> `HistogramPlot`
- `PlotHeatmap(flatData, rows, cols, colormap)` -> `HeatmapPlot`
- `PlotStream(capacity, ...)` -> `StreamingLinePlot` (ring-buffer telemetry)
- `PlotOhlc(barsOrSpans, ...)` / `PlotCandlestick(barsOrSpans, ...)` -> `OhlcPlot` / `CandlestickPlot`
- `PlotContour(flatData, rows, cols, ...)` -> `ContourPlot` (Marching Squares iso-levels)
- `PlotSurface3D(flatZ, rows, cols, ...)` -> `Surface3DPlot` (rotated shaded 3D mesh)

For zero-allocation rendering onto existing framebuffers, call `fig.RenderToFramebuffer(fb)` or `fig.Render(canvas, width, height)`. For tile-compute rasterization via `VectorCommandBuffer` and `GpuTileComputeRasterizer`, call `fig.RenderWithTileCompute(width, height, backend)` (defaults to `CpuTileComputeBackend.Instance`).

### Interactive Pan, Zoom & Hit-Testing

```csharp
var dims = new PlotDimensions(1280, 720);
fig.ZoomAt(pixelX: 640f, pixelY: 360f, zoomFactor: 1.5, dims);
fig.Pan(deltaPixelsX: 40f, deltaPixelsY: -20f, dims);

HitTestResult? nearest = fig.HitTest(pixelX: 640f, pixelY: 360f, dims, maxRadiusPixels: 16f);
var allHits = fig.HitTestAll(pixelX: 640f, pixelY: 360f, dims, maxRadiusPixels: 16f);

fig.ResetZoom();
fig.RemovePlottable(signal);
```

---

## 2. High-Speed Decimation & Multi-Backend GPU Offload

### CPU Decimation (`LttbKernels` & `MinMaxKernels`)

```csharp
using Glacier.Plot.Decimation;

int written = LttbKernels.DownsampleUniform(samples, xStart: 0f, xStep: 1f, targetPoints: 1920, outX, outY);
int mmWritten = MinMaxKernels.DownsampleUniform(samples, xStart: 0f, xStep: 1f, bucketCount: 960, outX, outY);
```

### Multi-Backend GPU Compute (`GpuPlotAccelerator` & `GpuStatsAccelerator`)

`GpuPlotAccelerator` (`Glacier.Plot.Compute`) and `GpuStatsAccelerator` (`Glacier.Plot.Statistical.Compute`) execute across:
- `GpuTarget.Nvidia` — NVIDIA CUDA PTX kernels
- `GpuTarget.Amd` — AMD ROCm/HIP COv5 kernels (`glacier_plot_kernels.hsaco` via `AmdRdnaEngine`, or AMD Vulkan when HIP is absent)
- `GpuTarget.Vulkan` — Universal Vulkan 1.1–1.3+ SPIR-V compute shaders (`VulkanEngine`)
- `GpuTarget.Auto` — Automatic selection (NVIDIA -> AMD -> Vulkan -> CPU SIMD) for large workloads
- `GpuTarget.Cpu` — Multi-threaded AVX-512 / AVX2 / AdvSimd CPU SIMD

Explicit GPU targets (`Nvidia`, `Amd`, `Vulkan`) never fall back silently to CPU; they throw `PlatformNotSupportedException` if unavailable or `InvalidOperationException` on backend failure.

```csharp
using Glacier.Plot.Compute;
using Glacier.Plot.Core;

bool hasAnyGpu = GpuPlotAccelerator.IsGpuAvailable; // IsNvidiaAvailable || IsAmdAvailable || IsVulkanAvailable
int count = GpuPlotAccelerator.MinMaxDownsample(xSpan, ySpan, targetPixelWidth: 2000, outX, outY, target: GpuTarget.Auto);
GpuPlotAccelerator.TransformCoordinates(xSpan, ySpan, pxOut, pyOut, converter, target: GpuTarget.Vulkan);
GpuPlotAccelerator.ComputeBucketAverages(xSpan, ySpan, bucketCount: 1000, avgX, avgY, target: GpuTarget.Amd);

// Release pooled CUDA, HIP, and Vulkan streams and buffers cleanly when finished:
GpuPlotAccelerator.ReleaseGpuResources();
```

`GpuStatsAccelerator` exposes `EvaluateKde` (1D) and `EvaluateKde2D` across the same `GpuTarget` backends and `ReleaseGpuResources()`.

---

## 3. Statistical Charts & Grammar (`Chart`)

Build multi-layer statistical plots directly from a `Glacier.Polaris.DataFrame` via `Glacier.Plot.Statistical.Grammar.Chart`:

```csharp
using Glacier.Plot.Statistical.Grammar;

var chart = Chart.FromDataFrame(df)
    .Encode(x: "Group", y: "LatencyMs", color: "Group")
    .WithTitle("Latency Distribution")
    .GeomViolin(showBox: true)
    .FacetGrid(col: "Region");

byte[] png = chart.UnderlyingFigure.RenderGlacierPng(1600, 900);
```

Standalone statistical plottables and kernels under `Glacier.Plot.Statistical` include `BoxPlot`, `BoxenPlot`, `ViolinPlot`, `KdePlot`, `RegressionPlot`, `DescriptiveStats`, `CorrelationKernels`, `KdeKernels`, and `RegressionKernels`.

---

## 4. Polaris & Tensor Interop

- **`PolarisPlotExtensions`:** Plot directly from `DataFrame` columns (`df.PlotLine("X", "Y")`, `df.PlotScatter(...)`, `df.PlotHistogram(...)`, `df.PlotCandlestick(...)`, `df.PlotOhlc(...)`, or `fig.PlotLine(xSeries, ySeries)` via zero-copy `AsFloatMemory()`).
- **`TensorPlotExtensions`:** Plot 1D `Tensor<float>` waveforms (`fig.PlotLine(tensor)`) or 2D scalar fields (`fig.PlotHeatmap`, `fig.PlotContour`, `fig.PlotSurface3D`).
- **`GlacierGraphicsPlotExtensions`:** Call `RenderToFramebuffer`, `RenderWithTileCompute`, `RenderGlacierPng`, `SaveGlacierPng`, `RenderGlacierJpeg`, `SaveGlacierJpeg`, `RenderGlacierWebp`, `SaveGlacierWebp`, or `RenderToGlacierCanvas` on `Figure`.

---

## 5. Sample Runner

```powershell
dotnet run --project samples/Glacier.Plot.Demo/Glacier.Plot.Demo.csproj -c Release -- --headless
```
