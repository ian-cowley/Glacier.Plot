namespace Glacier.Plot.Tests;

using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Xml.Linq;
using Glacier.Graphics;
using Glacier.Graphics.Codecs.Jpeg;
using Glacier.Graphics.Codecs.Webp;
using Glacier.Graphics.Raster;
using Glacier.Graphics.Vector;
using Glacier.Plot.Core;
using Glacier.Plot.Decimation;
using Glacier.Plot.Figures;
using Glacier.Plot.Interop;
using Glacier.Plot.Plottables;
using Glacier.Plot.Rendering;
using Xunit;

public class V2VisualAndFunctionalTests
{
    [Fact]
    public void SvgGraphicsCanvas_ProducesStructuredXmlWithEscapedLabelsPathsAndStreamParity()
    {
        using var fig = new Figure
        {
            Title = "Latency & Jitter <P99>",
            Theme = PlotTheme.Dark,
            ShowLegend = true,
            LegendPosition = LegendLocation.TopRight
        };
        fig.XAxis.Label = "Sample Index";
        fig.YAxis.Label = "Duration (ms) & Drift";

        fig.PlotSignal(new float[] { 1.2f, 3.8f, 2.4f, 6.1f, 4.5f }, xStart: 0f, xStep: 10f, label: "Signal <A>", color: Colors.Cyan);
        fig.PlotScatter(new float[] { 0f, 20f, 40f }, new float[] { 1.2f, 2.4f, 4.5f }, label: "Anchors", color: Colors.Amber);

        const int width = 640;
        const int height = 360;
        using var svgCanvas = new SvgGraphicsCanvas(width, height);
        fig.Render(svgCanvas, width, height);

        string svg = svgCanvas.ToSvgString();
        Assert.Equal(svg, svgCanvas.ToString());

        XDocument doc = XDocument.Parse(svg);
        XElement root = doc.Root!;
        Assert.Equal("svg", root.Name.LocalName);
        Assert.Equal("640", root.Attribute("width")?.Value);
        Assert.Equal("360", root.Attribute("height")?.Value);

        var paths = root.Descendants().Where(static e => e.Name.LocalName == "path").ToList();
        Assert.NotEmpty(paths);
        Assert.All(paths, p => Assert.False(string.IsNullOrWhiteSpace(p.Attribute("d")?.Value)));

        var textElements = root.Descendants().Where(static e => e.Name.LocalName == "text").ToList();
        Assert.Contains(textElements, t => t.Value == "Latency & Jitter <P99>");
        Assert.Contains(textElements, t => t.Value == "Sample Index");
        Assert.Contains(textElements, t => t.Value == "Signal <A>");

        XElement? rotatedY = textElements.FirstOrDefault(t => t.Value == "Duration (ms) & Drift");
        Assert.NotNull(rotatedY);
        Assert.Contains("rotate(-90", rotatedY!.Attribute("transform")?.Value);

        using var ms = new MemoryStream();
        svgCanvas.SaveTo(ms);
        Assert.Equal(svg, Encoding.UTF8.GetString(ms.ToArray()));
    }

    [Fact]
    public void WebpAndJpegExports_RoundTripDecodeWithExactWebpPixelsAndHighJpegFidelity()
    {
        using var fig = new Figure
        {
            Title = "Codec Round-Trip",
            Theme = PlotTheme.Dark,
            ShowLegend = true
        };
        fig.XAxis.Label = "Bucket";
        fig.YAxis.Label = "Value";
        fig.PlotBars(new float[] { 1f, 2f, 3f, 4f }, new float[] { 12f, 28f, 18f, 34f }, label: "Bars", color: Colors.Cyan);
        fig.PlotLine(new float[] { 1f, 2f, 3f, 4f }, new float[] { 10f, 22f, 20f, 30f }, label: "Trend", color: Colors.Amber);

        const int width = 320;
        const int height = 240;

        using LinearFramebuffer reference = fig.RenderToFramebuffer(width, height);

        // Lossless WebP (VP8L) must round-trip pixel-for-pixel
        byte[] webpBytes = fig.RenderGlacierWebp(width, height, WebpEncodeOptions.Default);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(webpBytes, 0, 4));
        Assert.Equal("WEBP", Encoding.ASCII.GetString(webpBytes, 8, 4));
        using LinearFramebuffer decodedWebp = WebpDecoder.Decode(webpBytes);
        Assert.Equal(width, decodedWebp.Width);
        Assert.Equal(height, decodedWebp.Height);
        Assert.True(reference.AsByteSpan().SequenceEqual(decodedWebp.AsByteSpan()),
            "Lossless VP8L WebP decode must match rendered LinearFramebuffer byte-for-byte.");

        // JPEG (YCbCr444 Q92) must decode cleanly at exact dimensions with low RGB MAE
        byte[] jpegBytes = fig.RenderGlacierJpeg(width, height, quality: 92, subsampling: JpegSubsampling.YCbCr444);
        Assert.Equal(0xFF, jpegBytes[0]);
        Assert.Equal(0xD8, jpegBytes[1]);
        Assert.Equal(0xFF, jpegBytes[^2]);
        Assert.Equal(0xD9, jpegBytes[^1]);

        using LinearFramebuffer decodedJpeg = JpegDecoder.Decode(jpegBytes);
        Assert.Equal(width, decodedJpeg.Width);
        Assert.Equal(height, decodedJpeg.Height);

        ReadOnlySpan<Rgba32> refPixels = reference.AsRgbaSpan();
        ReadOnlySpan<Rgba32> jpgPixels = decodedJpeg.AsRgbaSpan();
        double sumAbsDiff = 0;
        for (int i = 0; i < refPixels.Length; i++)
        {
            sumAbsDiff += Math.Abs(refPixels[i].R - jpgPixels[i].R)
                        + Math.Abs(refPixels[i].G - jpgPixels[i].G)
                        + Math.Abs(refPixels[i].B - jpgPixels[i].B);
        }
        double meanChannelError = sumAbsDiff / (refPixels.Length * 3.0);
        Assert.True(meanChannelError < 6.0, $"Expected mean JPEG channel error < 6.0, got {meanChannelError:F2}.");

        // File export helpers SaveWebp / SaveJpeg
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_plot_codec_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string webpPath = Path.Combine(tempDir, "chart.webp");
            string jpgPath = Path.Combine(tempDir, "chart.jpg");
            fig.SaveGlacierWebp(webpPath, width, height);
            fig.SaveGlacierJpeg(jpgPath, width, height, quality: 88);
            Assert.Equal(webpBytes, File.ReadAllBytes(webpPath));
            Assert.True(new FileInfo(jpgPath).Length > 400);
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void OhlcPlotAndCandlestickPlot_SupportInPlaceUpdateHitTestingAndColoring()
    {
        OhlcBar[] initialBars =
        [
            new OhlcBar(1f, 100f, 105f, 98f, 104f),
            new OhlcBar(2f, 104f, 106f, 99f, 100f)
        ];

        using var fig = new Figure { Title = "OHLC & Candle Functional" };
        var ohlc = fig.PlotOhlc(initialBars, "Index");
        ohlc.TickWidth = 0.6f;
        Assert.Equal(2, ohlc.Count);

        long vBefore = fig.Version;
        OhlcBar[] expandedBars =
        [
            new OhlcBar(1f, 50f, 55f, 48f, 54f),
            new OhlcBar(2f, 54f, 56f, 50f, 51f),
            new OhlcBar(3f, 51f, 60f, 49f, 59f),
            new OhlcBar(4f, 59f, 61f, 53f, 54f)
        ];
        ohlc.UpdateData(expandedBars);
        Assert.True(fig.Version > vBefore);
        Assert.Equal(4, ohlc.Count);

        var dims = new PlotDimensions(480, 320);
        var limits = fig.ComputeEffectiveLimits();
        var conv = new CoordinateConverter(dims, limits);

        // Hit-test bar #2 (X=3, Close=59)
        Assert.True(ohlc.TryHitTest(conv.GetPixelX(3f), conv.GetPixelY(55f), conv, 12f, out var hit));
        Assert.Equal(2, hit.PointIndex);
        Assert.Equal(3f, hit.DataX, 3);
        Assert.Equal(59f, hit.DataY, 3);
        Assert.False(ohlc.TryHitTest(dims.DataLeft - 40f, dims.DataTop - 40f, conv, 5f, out _));

        using var fb = fig.RenderToFramebuffer(480, 320);
        int bullPx = (int)MathF.Round(conv.GetPixelX(3f));
        int bullPy = (int)MathF.Round(conv.GetPixelY(55f));
        Rgba32 bullSample = fb.GetPixel(bullPx, bullPy);
        Assert.True(bullSample.G > bullSample.R, "Bullish OHLC bar stem should render with green dominance.");

        // Candlestick span mismatch validation & hollow bullish update
        Assert.Throws<ArgumentException>(() =>
            new CandlestickPlot([1f, 2f], [10f], [12f, 13f], [9f, 10f], [11f, 12f]));

        using var candleFig = new Figure();
        var candle = candleFig.PlotCandlestick([1f, 2f], [10f, 12f], [14f, 15f], [9f, 10f], [13f, 11f], "Candles");
        candle.HollowBullish = true;
        long cv = candleFig.Version;
        candle.UpdateData([10f, 20f], [100f, 110f], [115f, 118f], [95f, 102f], [112f, 104f]);
        Assert.True(candleFig.Version > cv);
        Assert.Equal(2, candle.Count);
        Assert.True(candle.GetLimits().XMax > 20.0);
        Assert.True(candle.GetLimits().YMax >= 118.0);
        Assert.Equal(0x89, candleFig.RenderToBytes(320, 240)[0]);
    }

    [Fact]
    public void Surface3DAndContourPlots_RespondToCameraAndRenderingOptionsAndValidateInputs()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new Surface3DPlot(new float[4], rows: 1, cols: 4));
        Assert.Throws<ArgumentException>(() => new Surface3DPlot(new float[5], rows: 2, cols: 3));
        Assert.Throws<ArgumentException>(() => new ContourPlot(new float[4], rows: 2, cols: 2, xMin: 5f, xMax: 5f));

        const int rows = 16;
        const int cols = 16;
        float[] z = new float[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            float y = -2f + 4f * r / (rows - 1);
            for (int c = 0; c < cols; c++)
            {
                float x = -2f + 4f * c / (cols - 1);
                z[r * cols + c] = MathF.Sin(x) * MathF.Cos(y);
            }
        }

        using var figA = new Figure { Title = "Surface View A", ShowLegend = false };
        var surfA = figA.PlotSurface3D(z, rows, cols, ColorMap.Plasma, -2f, 2f, -2f, 2f);
        surfA.AzimuthDegrees = -45f;
        surfA.ElevationDegrees = 25f;
        surfA.ShowWireframe = true;

        using var figB = new Figure { Title = "Surface View B", ShowLegend = false };
        var surfB = figB.PlotSurface3D(z, rows, cols, ColorMap.Viridis, -2f, 2f, -2f, 2f);
        surfB.AzimuthDegrees = 35f;
        surfB.ElevationDegrees = 55f;
        surfB.ShowWireframe = false;

        using LinearFramebuffer fbA = figA.RenderToFramebuffer(320, 240);
        using LinearFramebuffer fbB = figB.RenderToFramebuffer(320, 240);
        Assert.False(fbA.AsByteSpan().SequenceEqual(fbB.AsByteSpan()),
            "Changing Surface3DPlot azimuth, elevation, colormap, and wireframe must alter rendered output.");

        // ContourPlot with FillBackground=false draws crisp vector iso-lines onto SVG without embedded raster
        using var contourFig = new Figure { Title = "Iso Contours Only", ShowLegend = false };
        var contour = contourFig.PlotContour(z, rows, cols, levelCount: 6, colormap: ColorMap.Inferno, xMin: -2f, xMax: 2f, yMin: -2f, yMax: 2f);
        contour.FillBackground = false;
        using var svg = new SvgGraphicsCanvas(360, 280);
        contourFig.Render(svg, 360, 280);
        string xml = svg.ToSvgString();
        Assert.DoesNotContain("<image ", xml);
        Assert.Contains("<path ", xml);
    }

    [Fact]
    public void SignalPlotAndStreamingLinePlot_HandleWrapAroundFilledCurvesAndHitTesting()
    {
        using var fig = new Figure { Title = "Signal & Stream", ShowLegend = false };

        float[] y = new float[300];
        for (int i = 0; i < y.Length; i++) y[i] = 5f + MathF.Sin(i * 0.1f) * 3f;
        var sig = fig.PlotSignal(y.AsSpan(), xStart: 10f, xStep: 0.5f, label: "Wave", color: Colors.Cyan);
        sig.Style.IsFilled = true;
        sig.Style.FillAlpha = 120;

        var stream = fig.PlotStream(capacity: 8, label: "Ring", color: Colors.Amber);
        stream.Append([1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f]); // wraps ring beyond capacity 8
        Assert.Equal(8, stream.Count);
        Assert.Equal(10L, stream.TotalPushed);

        var streamLimits = stream.GetLimits();
        Assert.Equal(2.0, streamLimits.XMin, 3);
        Assert.Equal(9.0, streamLimits.XMax, 3);
        Assert.Equal(3.0, streamLimits.YMin, 3);
        Assert.Equal(10.0, streamLimits.YMax, 3);

        var dims = new PlotDimensions(400, 300);
        var conv = new CoordinateConverter(dims, fig.ComputeEffectiveLimits());
        Assert.True(sig.TryHitTest(conv.GetPixelX(10f), conv.GetPixelY(y[0]), conv, 10f, out var sigHit));
        Assert.Equal(0, sigHit.PointIndex);

        byte[] png = fig.RenderGlacierPng(400, 300);
        Assert.Equal(0x89, png[0]);
    }

    [Fact]
    public void LttbAndMinMaxDecimation_PreserveExtremaMonotonicXAndVectorPaths()
    {
        const int n = 4096;
        float[] x = new float[n];
        float[] y = new float[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = i * 0.25f;
            y[i] = MathF.Sin(i * 0.02f) * 5f;
        }
        y[901] = 142.5f;   // sharp positive impulse
        y[2713] = -138.0f; // sharp negative impulse

        const int lttbTarget = 128;
        float[] lttbX = new float[lttbTarget];
        float[] lttbY = new float[lttbTarget];
        int lttbWritten = LttbKernels.Downsample(x, y, lttbTarget, lttbX, lttbY);

        Assert.Equal(lttbTarget, lttbWritten);
        Assert.Equal(x[0], lttbX[0]);
        Assert.Equal(y[0], lttbY[0]);
        Assert.Equal(x[^1], lttbX[^1]);
        Assert.Equal(y[^1], lttbY[^1]);
        for (int i = 1; i < lttbWritten; i++)
        {
            Assert.True(lttbX[i] > lttbX[i - 1], $"LTTB X must stay strictly increasing at index {i}.");
        }
        Assert.Contains(lttbY, static v => MathF.Abs(v - 142.5f) < 1e-3f);
        Assert.Contains(lttbY, static v => MathF.Abs(v - (-138.0f)) < 1e-3f);

        // MinMax preserves global min and max and stays chronologically ordered per bucket
        const int pixelBuckets = 64;
        float[] mmX = new float[pixelBuckets * 2];
        float[] mmY = new float[pixelBuckets * 2];
        int mmWritten = MinMaxKernels.Downsample(x, y, pixelBuckets, mmX, mmY);
        Assert.True(mmWritten > 0 && mmWritten <= pixelBuckets * 2);
        Assert.Contains(mmY[..mmWritten], static v => MathF.Abs(v - 142.5f) < 1e-3f);
        Assert.Contains(mmY[..mmWritten], static v => MathF.Abs(v - (-138.0f)) < 1e-3f);
        for (int i = 1; i < mmWritten; i++)
        {
            Assert.True(mmX[i] >= mmX[i - 1], $"MinMax X must remain non-decreasing at index {i}.");
        }

        // VectorPath direct output works for both LTTB and MinMax
        var conv = new CoordinateConverter(new PlotDimensions(400, 300), new AxisLimits(0, x[^1], -150, 150));
        var lttbPath = new VectorPath();
        var mmPath = new VectorPath();
        Assert.Equal(lttbTarget, LttbKernels.DownsampleUniformToPath(y, 0f, 0.25f, lttbTarget, conv, lttbPath));
        Assert.True(MinMaxKernels.DownsampleUniformToPath(y, 0f, 0.25f, pixelBuckets, conv, mmPath) > 0);
        Assert.True(lttbPath.PointCount >= lttbTarget);
        Assert.True(mmPath.PointCount > 0);

        // Invalid boundary contracts
        Assert.Throws<ArgumentOutOfRangeException>(() => LttbKernels.Downsample(x, y, 0, lttbX, lttbY));
        Assert.Throws<ArgumentException>(() => MinMaxKernels.Downsample(x.AsSpan(0, 10), y.AsSpan(0, 8), 4, mmX, mmY));
    }

    [Fact]
    public void FigureVersion_AndSignalPlotUpdateData_MaintainMonotonicVersioningZeroAllocSteadyStateAndDetach()
    {
        using var fig = new Figure();
        long version = fig.Version;

        float[] xBuf = [0f, 1f, 2f, 3f, 4f, 5f];
        float[] yBuf = [1f, 2f, 3f, 4f, 5f, 6f];
        var sig = fig.PlotLine(xBuf.AsSpan(), yBuf.AsSpan(), label: "Channel");
        Assert.True(fig.Version > version);
        version = fig.Version;

        // Every UpdateData overload bumps Figure.Version
        sig.UpdateData(new float[] { 2f, 4f, 6f, 8f }.AsSpan(), xStart: 1f, xStep: 0.5f);
        Assert.True(fig.Version > version);
        version = fig.Version;

        sig.UpdateData(new float[] { 0f, 2f, 4f }.AsSpan(), new float[] { 10f, 20f, 30f }.AsSpan());
        Assert.True(fig.Version > version);
        version = fig.Version;

        sig.UpdateData((ReadOnlyMemory<float>)new float[] { 3f, 6f, 9f }, xStart: 0f, xStep: 2f);
        Assert.True(fig.Version > version);
        version = fig.Version;

        sig.UpdateData((ReadOnlyMemory<float>)new float[] { 1f, 2f }, (ReadOnlyMemory<float>)new float[] { 5f, 15f });
        Assert.True(fig.Version > version);
        version = fig.Version;

        // Warm up equal-capacity Span UpdateData, then prove 0 B steady-state managed allocation
        float[] steadyY = new float[64];
        for (int i = 0; i < steadyY.Length; i++) steadyY[i] = i * 0.1f;
        sig.UpdateData(steadyY.AsSpan(), xStart: 0f, xStep: 1f);
        version = fig.Version;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int iter = 0; iter < 40; iter++)
        {
            sig.UpdateData(steadyY.AsSpan(), xStart: 0f, xStep: 1f);
        }
        long allocAfter = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0L, allocAfter - allocBefore);
        Assert.Equal(version + 40, fig.Version);

        // Removing the plottable bumps Figure.Version and detaches its notifier
        Assert.True(fig.RemovePlottable(sig));
        long detachedVersion = fig.Version;
        Assert.True(detachedVersion > version + 40);

        sig.UpdateData(steadyY.AsSpan(), xStart: 1f, xStep: 1f);
        Assert.Equal(detachedVersion, fig.Version);
    }
}
