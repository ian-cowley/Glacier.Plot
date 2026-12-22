# Tutorial: Getting Started with Glacier.Plot

This tutorial walks through building `Glacier.Plot`, running the 10-million-point sample program, and rendering your first PNG and SVG charts in C#.

## Prerequisites

- **.NET 10 SDK** installed on Windows, Linux, or macOS.
- Repository cloned locally (or a new console app with `dotnet add package Glacier.Plot`).

## Step 1: Build and Test the Repository

From the `Glacier.Plot` root directory:

```powershell
dotnet build Glacier.Plot.slnx -c Release
dotnet test Glacier.Plot.slnx -c Release

# On CPU-only CI runners without GPU drivers:
dotnet test tests/Glacier.Plot.Tests/Glacier.Plot.Tests.csproj -c Release --filter "Hardware!=Gpu"
```

## Step 2: Run the 10M-Point Demo

Run `Glacier.Plot.Demo` to watch `LttbKernels` downsample 10,000,000 points and write sample charts into the `output/` folder beside the compiled executable:

```powershell
dotnet run --project samples/Glacier.Plot.Demo/Glacier.Plot.Demo.csproj -c Release
```

## Step 3: Create Your First Figure

In your own `.NET 10` project (`dotnet add package Glacier.Plot`), plot a sample sine wave and export both PNG and SVG:

```csharp
using Glacier.Plot.Core;
using Glacier.Plot.Figures;

float[] xs = new float[1000];
float[] ys = new float[1000];
for (int i = 0; i < xs.Length; i++)
{
    xs[i] = i * 0.01f;
    ys[i] = MathF.Sin(xs[i] * 2f * MathF.PI);
}

using var fig = new Figure
{
    Title = "Signal Wave",
    Theme = PlotTheme.Dark,
    ShowLegend = true
};
fig.XAxis.Label = "Time (s)";
fig.YAxis.Label = "Amplitude";

fig.PlotLine(xs, ys, label: "Sine", color: Colors.Cyan);
fig.SavePng("signal.png", width: 1280, height: 720);
fig.SaveSvg("signal.svg", width: 1280, height: 720);
```

## Step 4: Next Stops

- Continue to [Tutorial 02: Glacier.Plot v2.1.0 Deep Dive](02_v2_deep_dive.md) for `Figure.Version`, zero-alloc `SignalPlot.UpdateData`, SVG/WebP/JPEG round-trips, OHLC/3D/contour charts, and GPU decimation.
- Read [`docs/manual.md`](../manual.md) for `HeatmapPlot`, `StreamingLinePlot`, `GpuPlotAccelerator`, and `Chart.FromDataFrame`.
- Read [`docs/architecture.md`](../architecture.md) for CUDA stream pooling and SIMD bucket decimation details.
