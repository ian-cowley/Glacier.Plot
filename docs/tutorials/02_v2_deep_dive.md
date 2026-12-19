# Tutorial 02: Glacier.Plot v2.0.0 Deep Dive

`Glacier.Plot` `2.0.0` runs on pure managed `Glacier.Graphics 2.0.0` with zero native C++ UI dependencies: no SkiaSharp, no surprise missing `.so` on a headless build box, and no heap churn during 60/120 FPS signal updates. This guide covers monotonic `Figure.Version` tracking, zero-allocation `SignalPlot.UpdateData`, lossless WebP/JPEG/SVG exports, OHLC/3D/contour charts, and multi-backend GPU decimation.

## 1. Monotonic `Figure.Version` and Zero-Alloc `SignalPlot.UpdateData`

Every mutation to a `Figure`, its `XAxis`/`YAxis`, or an attached plottable increments `Figure.Version`. UI hosts (`Glacier.Desktop`, `Glacier.Notebook`, WebView renderers) poll `Figure.Version` instead of re-rasterizing idle charts. Once capacity fits, `SignalPlot.UpdateData(ReadOnlySpan<float>, ...)` overwrites internal arrays with `0 B` of managed heap allocation.

```csharp
using Glacier.Plot.Core;
using Glacier.Plot.Figures;

using var fig = new Figure { Title = "Live Telemetry", Theme = PlotTheme.Dark };
float[] buffer = new float[1024];
var sig = fig.PlotSignal(buffer.AsSpan(), xStart: 0f, xStep: 0.01f, label: "Sensor", color: Colors.Cyan);

long versionBefore = fig.Version;
buffer[10] = 3.25f;
sig.UpdateData(buffer.AsSpan(), xStart: 0f, xStep: 0.01f);
// fig.Version == versionBefore + 1, managed allocations during steady-state update == 0 B
```

Calling `fig.RemovePlottable(sig)` detaches the version notifier immediately so updating a retired plot no longer dirties the parent `Figure`.

## 2. SVG Structure, Lossless WebP, JPEG, and Tile-Compute Rasterization

`Figure` targets four rendering surfaces from one scene graph:

- `SvgGraphicsCanvas` (`Glacier.Plot.Rendering`) emits structured SVG 1.1/2.0 XML with XML-escaped labels and `rotate(-90 ...)` Y-axis titles.
- `RenderGlacierWebp` encodes lossless VP8L `RIFF/WEBP` frames (decodeable bit-for-bit via `WebpDecoder.Decode`).
- `RenderGlacierJpeg` encodes baseline JPEG with selectable `JpegSubsampling` (`YCbCr420` or `YCbCr444`).
- `RenderWithTileCompute(width, height, backend)` dispatches `VectorCommandBuffer` tiles through `TileComputePlotCanvas`.

```csharp
using Glacier.Graphics.Codecs.Jpeg;
using Glacier.Graphics.Codecs.Webp;
using Glacier.Plot.Interop;
using Glacier.Plot.Rendering;

using var svg = new SvgGraphicsCanvas(800, 450);
fig.Render(svg, 800, 450);
string xml = svg.ToSvgString();

byte[] webp = fig.RenderGlacierWebp(800, 450, WebpEncodeOptions.Default);
byte[] jpeg = fig.RenderGlacierJpeg(800, 450, quality: 92, subsampling: JpegSubsampling.YCbCr444);
```

## 3. Financial OHLC/Candlesticks, Contours, and 3D Surfaces

`OhlcPlot` and `CandlestickPlot` batch bullish and bearish stems into reusable `VectorPath` instances, expose `UpdateData(ReadOnlySpan<OhlcBar>)`, and support pixel-radius `TryHitTest`. `ContourPlot` extracts Marching Squares iso-levels (`FillBackground = false` renders pure vector contour lines cleanly in SVG), while `Surface3DPlot` shades rotated 3D meshes with painter's sorting.

```csharp
using Glacier.Plot.Plottables;

OhlcBar[] bars =
[
    new OhlcBar(1f, 100f, 106f, 98f, 104f),
    new OhlcBar(2f, 104f, 108f, 101f, 102f)
];
var candles = fig.PlotCandlestick(bars, "BTC");
candles.HollowBullish = true;

float[] grid = [0.0f, 0.4f, 0.8f, 0.4f, 1.0f, 0.4f, 0.8f, 0.4f, 0.0f];
var surf = fig.PlotSurface3D(grid, rows: 3, cols: 3, colormap: ColorMap.Plasma);
surf.AzimuthDegrees = -35f;
surf.ElevationDegrees = 28f;
```

## 4. LTTB, MinMax Decimation, and Multi-Backend GPU Offload

`SignalPlot` selects `LttbKernels` for moderate series (`> 2 * width` points) and `MinMaxKernels` for dense envelope waveforms (`> 50 * width` points) so spikes never vanish between samples. For explicit GPU dispatch across NVIDIA CUDA, AMD ROCm/HIP (`glacier_plot_kernels.hsaco`), or Vulkan 1.3 SPIR-V, call `GpuPlotAccelerator` with `GpuTarget`:

```csharp
using Glacier.Plot.Compute;
using Glacier.Plot.Decimation;

int lttbCount = LttbKernels.Downsample(xs, ys, targetPoints: 1280, outX, outY);
int gpuCount = GpuPlotAccelerator.MinMaxDownsample(xs, ys, targetPixelWidth: 1280, outX, outY, GpuTarget.Auto);
```

Explicit targets (`GpuTarget.Nvidia`, `GpuTarget.Amd`, `GpuTarget.Vulkan`) throw `PlatformNotSupportedException` when hardware is absent rather than quietly running CPU code while pretending to be a GPU.

## 5. Debugging Pitfalls

- **Plotting a `Surface3DPlot` alongside a 2D line on the same `Figure`:** `Surface3DPlot.GetLimits()` returns normalized `[-1.2, 1.2]` bounds for camera projection, which distorts 2D axes if mixed on one `Figure`. Keep 3D surfaces in their own `Figure`.
- **Heatmap or filled `ContourPlot` in SVG exports:** Raster field backgrounds serialize as embedded base64 `<image>` tags inside SVG; set `contour.FillBackground = false` when you need pure vector iso-lines.
- **Calling `GpuPlotAccelerator` with explicit `GpuTarget.Nvidia` in CI:** Tag hardware tests with `[Trait("Hardware", "Gpu")]` or pass `GpuTarget.Cpu` / `GpuTarget.Auto` on driverless runners.
- **Forgetting `fig.Clear()` or `Dispose()` on `StreamingLinePlot`:** `StreamingLinePlot` holds a 64-byte aligned unmanaged ring buffer; dispose `Figure` when tearing down live telemetry windows.

## Next Step

Run the non-GPU `Glacier.Plot` suite (including `V2VisualAndFunctionalTests`) in Release mode:

```powershell
dotnet test Glacier.Plot.slnx -c Release -p:NuGetAudit=false --filter "Hardware!=Gpu"
```
