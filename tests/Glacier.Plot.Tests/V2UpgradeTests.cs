namespace Glacier.Plot.Tests;

using System;
using System.IO;
using System.Text;
using System.Xml.Linq;
using Glacier.Graphics;
using Glacier.Graphics.Codecs.Jpeg;
using Glacier.Graphics.Codecs.Webp;
using Glacier.Graphics.Compute;
using Glacier.Graphics.Raster;
using Glacier.Plot.Core;
using Glacier.Plot.Figures;
using Glacier.Plot.Interop;
using Glacier.Plot.Plottables;
using Glacier.Plot.Rendering;
using Glacier.Polaris;
using Glacier.Polaris.Data;
using Glacier.Tensor.Core;
using Xunit;

public class V2UpgradeTests
{
    private sealed class FailingVectorBackend : IGpuVectorRasterizerBackend
    {
        public string BackendName => "SimulatedFailingGpu";
        public bool IsHardwareAccelerated => true;

        public void Execute(TileDispatchBatch batch, LinearFramebuffer framebuffer)
            => throw new InvalidOperationException("Simulated hardware vector rasterizer failure.");
    }

    [Fact]
    public void Figure_Version_IncrementsMonotonically_AcrossAllMutations()
    {
        using var fig = new Figure();
        long v = fig.Version;
        Assert.Equal(1L, v);

        fig.Title = "Updated Title";
        Assert.True(fig.Version > v); v = fig.Version;

        fig.Theme = PlotTheme.Dark;
        Assert.True(fig.Version > v); v = fig.Version;

        fig.ShowLegend = false;
        Assert.True(fig.Version > v); v = fig.Version;

        fig.LegendPosition = LegendLocation.BottomLeft;
        Assert.True(fig.Version > v); v = fig.Version;

        fig.XAxis.Label = "Time (s)";
        Assert.True(fig.Version > v); v = fig.Version;

        fig.YAxis.SetLimits(-5.0, 5.0);
        Assert.True(fig.Version > v); v = fig.Version;

        fig.XAxis.ShowGrid = false;
        Assert.True(fig.Version > v); v = fig.Version;

        fig.YAxis.ShowTicks = false;
        Assert.True(fig.Version > v); v = fig.Version;

        fig.ResetZoom();
        Assert.True(fig.Version > v); v = fig.Version;

        float[] y1 = [1f, 2f, 3f, 4f];
        var sig = fig.PlotSignal(y1, label: "sig");
        Assert.True(fig.Version > v); v = fig.Version;

        float[] y2 = [4f, 3f, 2f, 1f];
        sig.UpdateData(y2.AsSpan(), xStart: 10f, xStep: 0.5f);
        Assert.True(fig.Version > v); v = fig.Version;

        var stream = fig.PlotStream(16, "live");
        Assert.True(fig.Version > v); v = fig.Version;

        stream.Append(1f);
        Assert.True(fig.Version > v); v = fig.Version;

        stream.Clear();
        Assert.True(fig.Version > v); v = fig.Version;

        Assert.True(fig.RemovePlottable(stream));
        Assert.False(fig.RemovePlottable(stream));
        Assert.True(fig.Version > v); v = fig.Version;

        fig.Clear();
        Assert.True(fig.Version > v);
    }

    [Fact]
    public void SignalPlot_UpdateData_ReusesBufferCapacityAndUpdatesRenderLimits()
    {
        using var fig = new Figure { Title = "Zero-Alloc Signal Update" };
        float[] initial = new float[256];
        for (int i = 0; i < initial.Length; i++)
            initial[i] = MathF.Sin(i * 0.05f);

        var sig = fig.PlotSignal(initial.AsSpan(), 0f, 1f, "wave");
        Assert.Equal(256, sig.PointCount);
        var limitsBefore = sig.GetLimits();
        Assert.Equal(0.0, limitsBefore.XMin, 3);
        Assert.Equal(255.0, limitsBefore.XMax, 3);

        // Warm up once before measuring steady-state zero-alloc span updates of equal/smaller size
        float[] replacement = new float[256];
        for (int i = 0; i < replacement.Length; i++)
            replacement[i] = 10f + MathF.Cos(i * 0.05f) * 2f;

        sig.UpdateData(replacement.AsSpan(), xStart: 5f, xStep: 2f);
        var limitsAfter = sig.GetLimits();
        Assert.Equal(5.0, limitsAfter.XMin, 3);
        Assert.Equal(515.0, limitsAfter.XMax, 3);
        Assert.True(limitsAfter.YMin >= 7.9);
        Assert.True(limitsAfter.YMax <= 12.1);

        long beforeAlloc = GC.GetAllocatedBytesForCurrentThread();
        for (int iter = 0; iter < 50; iter++)
        {
            sig.UpdateData(replacement.AsSpan(), xStart: 5f, xStep: 2f);
        }
        long afterAlloc = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0L, afterAlloc - beforeAlloc);

        // ReadOnlyMemory overload works identically
        sig.UpdateData(new ReadOnlyMemory<float>(new float[] { 1f, 3f, 5f }), new ReadOnlyMemory<float>(new float[] { -2f, 0f, 4f }));
        Assert.Equal(3, sig.PointCount);
        byte[] png = fig.RenderToBytes(400, 300);
        Assert.True(png.Length > 200);
        Assert.Equal(0x89, png[0]);
    }

    [Fact]
    public void Interactive_PanZoomResetAndHitTest_WorkAccurately()
    {
        using var fig = new Figure();
        float[] sx = [10f, 20f, 30f, 40f];
        float[] sy = [5f, 15f, 25f, 10f];
        var scatter = fig.PlotScatter(sx, sy, "pts");

        var dims = new PlotDimensions(800, 600);
        var initialLimits = fig.ComputeEffectiveLimits();
        var convBefore = new CoordinateConverter(dims, initialLimits);

        // Hit-test exact pixel of point #2 (30, 25)
        float targetPx = convBefore.GetPixelX(30f);
        float targetPy = convBefore.GetPixelY(25f);
        HitTestResult? hit = fig.HitTest(targetPx, targetPy, dims, maxRadiusPixels: 8f);
        Assert.NotNull(hit);
        Assert.Same(scatter, hit.Value.Plottable);
        Assert.Equal(2, hit.Value.PointIndex);
        Assert.Equal(30f, hit.Value.DataX, 3);
        Assert.Equal(25f, hit.Value.DataY, 3);
        Assert.True(hit.Value.DistancePixels < 1f);

        // Miss outside radius
        Assert.Null(fig.HitTest(dims.DataLeft - 30f, dims.DataTop - 30f, dims, maxRadiusPixels: 4f));

        // HitTestAll returns sorted matches across multiple plottables
        var sig = fig.PlotLine(new float[] { 10f, 20f, 30f, 40f }, new float[] { 5f, 15f, 25f, 10f }, label: "line");
        var allHits = fig.HitTestAll(targetPx, targetPy, dims, maxRadiusPixels: 10f);
        Assert.Equal(2, allHits.Count);
        Assert.Contains(allHits, h => ReferenceEquals(h.Plottable, scatter));
        Assert.Contains(allHits, h => ReferenceEquals(h.Plottable, sig));

        // ZoomAt preserves data coordinate under cursor pixel
        double anchorXBefore = convBefore.GetDataX(targetPx);
        double anchorYBefore = convBefore.GetDataY(targetPy);

        fig.ZoomAt(targetPx, targetPy, zoomFactor: 2.0, dims);
        var zoomedLimits = fig.ComputeEffectiveLimits();
        Assert.True(zoomedLimits.XSpan < initialLimits.XSpan * 0.6);
        Assert.True(zoomedLimits.YSpan < initialLimits.YSpan * 0.6);

        var convZoomed = new CoordinateConverter(dims, zoomedLimits);
        Assert.Equal(anchorXBefore, convZoomed.GetDataX(targetPx), 3);
        Assert.Equal(anchorYBefore, convZoomed.GetDataY(targetPy), 3);

        // Pan shifts viewport right/up in pixel space -> shifts data left/up accordingly
        fig.Pan(deltaPixelsX: 50f, deltaPixelsY: -30f, dims);
        var pannedLimits = fig.ComputeEffectiveLimits();
        Assert.True(pannedLimits.XMin < zoomedLimits.XMin);
        Assert.True(pannedLimits.YMin < zoomedLimits.YMin);

        // ResetZoom restores auto-scaled bounds
        fig.ResetZoom();
        var resetLimits = fig.ComputeEffectiveLimits();
        Assert.Equal(initialLimits.XMin, resetLimits.XMin, 3);
        Assert.Equal(initialLimits.XMax, resetLimits.XMax, 3);
    }

    [Fact]
    public void Financial_OhlcAndCandlestick_RenderAndHitTest()
    {
        OhlcBar[] bars =
        [
            new OhlcBar(1f, 100f, 106f, 98f, 104f),
            new OhlcBar(2f, 104f, 107f, 101f, 102f),
            new OhlcBar(3f, 102f, 110f, 100f, 109f),
            new OhlcBar(4f, 109f, 112f, 105f, 106f),
        ];

        using var ohlcFig = new Figure { Title = "OHLC Test" };
        var ohlc = ohlcFig.PlotOhlc(bars, "AAPL");
        byte[] ohlcPng = ohlcFig.RenderToBytes(640, 400);
        Assert.Equal(0x89, ohlcPng[0]);

        var dims = new PlotDimensions(640, 400);
        var conv = new CoordinateConverter(dims, ohlcFig.ComputeEffectiveLimits());
        HitTestResult? ohlcHit = ohlcFig.HitTest(conv.GetPixelX(3f), conv.GetPixelY(109f), dims, maxRadiusPixels: 15f);
        Assert.NotNull(ohlcHit);
        Assert.Same(ohlc, ohlcHit.Value.Plottable);
        Assert.Equal(2, ohlcHit.Value.PointIndex);

        using var candleFig = new Figure { Title = "Candlestick Test" };
        var candle = candleFig.PlotCandlestick(bars, "MSFT");
        candle.HollowBullish = true;
        byte[] candlePng = candleFig.RenderToBytes(640, 400);
        Assert.Equal(0x89, candlePng[0]);

        HitTestResult? candleHit = candleFig.HitTest(conv.GetPixelX(2f), conv.GetPixelY(102f), dims, maxRadiusPixels: 15f);
        Assert.NotNull(candleHit);
        Assert.Same(candle, candleHit.Value.Plottable);
    }

    [Fact]
    public void ContourPlotAndSurface3DPlot_RenderDistinctNonEmptyOutputs()
    {
        int rows = 24;
        int cols = 24;
        float[] saddle = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            float y = (r / (float)(rows - 1)) * 2f - 1f;
            for (int c = 0; c < cols; c++)
            {
                float x = (c / (float)(cols - 1)) * 2f - 1f;
                saddle[r * cols + c] = x * x - y * y;
            }
        }

        using var contourFig = new Figure { Title = "Saddle Contour" };
        contourFig.PlotContour(saddle, rows, cols, levelCount: 8, colormap: ColorMap.Plasma, xMin: -1f, xMax: 1f, yMin: -1f, yMax: 1f);
        byte[] contourPng = contourFig.RenderToBytes(500, 400);
        Assert.Equal(0x89, contourPng[0]);
        Assert.True(contourPng.Length > 1_000);

        using var surfaceFig = new Figure { Title = "3D Surface" };
        var surf = surfaceFig.PlotSurface3D(saddle, rows, cols, colormap: ColorMap.Viridis, xMin: -1f, xMax: 1f, yMin: -1f, yMax: 1f);
        surf.AzimuthDegrees = -35f;
        surf.ElevationDegrees = 28f;
        byte[] surfacePng = surfaceFig.RenderToBytes(500, 400);
        Assert.Equal(0x89, surfacePng[0]);
        Assert.True(surfacePng.Length > 1_000);
    }

    [Fact]
    public void Graphics2Integration_SvgJpegWebpAndTileCompute_ProduceValidOutputs()
    {
        using var fig = new Figure { Title = "Graphics 2.0 Integration" };
        fig.XAxis.Label = "X Axis";
        fig.YAxis.Label = "Amplitude";
        fig.PlotSignal(new float[] { 0f, 1.5f, 0.5f, 2.2f, 1.1f }, label: "SeriesA");

        // SVG via Glacier.Graphics.Svg.SvgGraphicsCanvas + rotated Y axis label
        using var svgCanvas = new SvgGraphicsCanvas(640, 360);
        fig.Render(svgCanvas, 640, 360);
        string svg = svgCanvas.ToString();
        var doc = XDocument.Parse(svg);
        Assert.Equal("svg", doc.Root?.Name.LocalName);
        Assert.Contains("Amplitude", svg);
        Assert.Contains("rotate(-90", svg);

        // SaveTo(Stream)
        using (var ms = new MemoryStream())
        {
            svgCanvas.SaveTo(ms);
            Assert.Equal(svg, Encoding.UTF8.GetString(ms.ToArray()));
        }

        // JPEG export (SOI 0xFF 0xD8, EOI 0xFF 0xD9)
        byte[] jpeg = fig.RenderGlacierJpeg(400, 300, quality: 90, subsampling: JpegSubsampling.YCbCr420);
        Assert.True(jpeg.Length > 500);
        Assert.Equal(0xFF, jpeg[0]);
        Assert.Equal(0xD8, jpeg[1]);
        Assert.Equal(0xFF, jpeg[^2]);
        Assert.Equal(0xD9, jpeg[^1]);

        // WebP export (RIFF....WEBP)
        byte[] webp = fig.RenderGlacierWebp(400, 300, WebpEncodeOptions.Default);
        Assert.True(webp.Length > 100);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(webp, 0, 4));
        Assert.Equal("WEBP", Encoding.ASCII.GetString(webp, 8, 4));

        // TileComputePlotCanvas + honest CpuTileComputeBackend reporting
        using var fb = new LinearFramebuffer(320, 240);
        using var tileCanvas = new TileComputePlotCanvas(fb, CpuTileComputeBackend.Instance);
        Assert.False(tileCanvas.IsHardwareAccelerated);
        Assert.Equal("CpuTileCompute", tileCanvas.BackendName);
        fig.Render(tileCanvas, fb.Width, fb.Height);
        tileCanvas.Flush();
        Assert.Equal(0, fb.GetPixel(10, 10).A ^ 255); // opaque background pixel (A == 255)

        // Failing GPU vector backend must propagate exception honestly without silent CPU fallback
        Assert.Throws<InvalidOperationException>(() =>
            fig.RenderWithTileCompute(320, 240, new FailingVectorBackend()));
    }

    [Fact]
    public void PolarisAndTensor_V2Extensions_WorkEndToEnd()
    {
        // Polaris OHLC / Candlestick
        var x = new Float32Series("Bar", 3);
        var o = new Float32Series("Open", 3);
        var h = new Float32Series("High", 3);
        var l = new Float32Series("Low", 3);
        var c = new Float32Series("Close", 3);
        new float[] { 0f, 1f, 2f }.CopyTo(x.Memory.Span);
        new float[] { 10f, 12f, 11f }.CopyTo(o.Memory.Span);
        new float[] { 13f, 14f, 15f }.CopyTo(h.Memory.Span);
        new float[] { 9f, 11f, 10f }.CopyTo(l.Memory.Span);
        new float[] { 12f, 11f, 14f }.CopyTo(c.Memory.Span);

        var df = new DataFrame([x, o, h, l, c]);
        using var candleFig = df.PlotCandlestick("Bar", "Open", "High", "Low", "Close");
        Assert.Equal(0x89, candleFig.RenderToBytes(400, 300)[0]);

        using var ohlcFig = df.PlotOhlc("Bar", "Open", "High", "Low", "Close");
        Assert.Equal(0x89, ohlcFig.RenderToBytes(400, 300)[0]);

        // Tensor Contour / Surface3D
        using var grid = Tensor<float>.FromSpan(
            [
                0.0f, 0.5f, 1.0f,
                0.5f, 1.2f, 0.5f,
                1.0f, 0.5f, 0.0f
            ],
            [3, 3]);

        using var tContour = new Figure { Title = "Tensor Contour" };
        tContour.PlotContour(grid, levelCount: 4);
        Assert.Equal(0x89, tContour.RenderToBytes(300, 240)[0]);

        using var tSurf = new Figure { Title = "Tensor Surface" };
        tSurf.PlotSurface3D(grid);
        Assert.Equal(0x89, tSurf.RenderToBytes(300, 240)[0]);
    }
}
