using System.Globalization;
using Glacier.Plot.Core;
using Glacier.Plot.Decimation;
using Glacier.Plot.Plottables;
using Glacier.Plot.Statistical.Kernels;
using Xunit;

namespace Glacier.Plot.Tests;

public class SecurityAndNumericalHardeningTests
{
    [Fact]
    public void LttbKernels_ShortOutputSpan_ThrowsArgumentException()
    {
        float[] x = [0f, 1f, 2f, 3f, 4f, 5f];
        float[] y = [0f, 1f, 0f, 1f, 0f, 1f];
        float[] shortOut = new float[2];
        float[] okOut = new float[4];

        Assert.Throws<ArgumentException>(() => LttbKernels.Downsample(x, y, 4, shortOut, okOut));
        Assert.Throws<ArgumentException>(() => LttbKernels.Downsample(x, y, 4, okOut, shortOut));
        Assert.Throws<ArgumentException>(() => LttbKernels.DownsampleUniform(y, 0f, 1f, 4, shortOut, okOut));
        Assert.Throws<ArgumentException>(() => LttbKernels.DownsampleUniform(y, 0f, 1f, 4, okOut, shortOut));
    }

    [Fact]
    public void MinMaxKernels_ShortOutputSpan_ThrowsArgumentException()
    {
        float[] x = [0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f];
        float[] y = [0f, 1f, 0f, 1f, 0f, 1f, 0f, 1f];
        float[] shortOut = new float[2];
        float[] okOut = new float[6];

        Assert.Throws<ArgumentException>(() => MinMaxKernels.Downsample(x, y, 3, shortOut, okOut));
        Assert.Throws<ArgumentException>(() => MinMaxKernels.Downsample(x, y, 3, okOut, shortOut));
        Assert.Throws<ArgumentException>(() => MinMaxKernels.DownsampleUniform(y, 0f, 1f, 3, shortOut, okOut));
        Assert.Throws<ArgumentException>(() => MinMaxKernels.DownsampleUniform(y, 0f, 1f, 3, okOut, shortOut));
    }

    [Fact]
    public void TickGenerator_InfinityAndUlpStall_TerminateCleanly()
    {
        Assert.Empty(TickGenerator.Generate(double.NegativeInfinity, 10.0));
        Assert.Empty(TickGenerator.Generate(0.0, double.PositiveInfinity));

        var ticks = TickGenerator.Generate(1e16, 1e16 + 10.0, approximateTicks: 5);
        Assert.True(ticks.Count <= 1000);

        var prevCulture = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
            var formatted = TickGenerator.Generate(0.0, 1.0, approximateTicks: 4);
            Assert.NotEmpty(formatted);
            Assert.All(formatted, t => Assert.DoesNotContain(',', t.Label));
        }
        finally
        {
            CultureInfo.CurrentCulture = prevCulture;
        }
    }

    [Fact]
    public void KdeKernels_FastExpScalar_PreservesNaN()
    {
        Assert.True(float.IsNaN(KdeKernels.FastExpScalar(float.NaN)));
        Assert.Equal(0f, KdeKernels.FastExpScalar(-100f));
        Assert.Equal(1f, KdeKernels.FastExpScalar(0f), 4);
    }

    [Fact]
    public void ContourPlot_LeadingNaN_DoesNotPoisonLevels()
    {
        float[] data = [float.NaN, 0f, 5f, 10f];
        var plot = new ContourPlot(data, rows: 2, cols: 2, levelCount: 3);
        var limits = plot.GetLimits();
        Assert.True(double.IsFinite(limits.XMin) && double.IsFinite(limits.XMax));
    }

    [Fact]
    public async Task StreamingLinePlot_ConcurrentAppendAndDispose_DoesNotAccessViolatedMemory()
    {
        for (int iter = 0; iter < 50; iter++)
        {
            var plot = new StreamingLinePlot(256);
            using var start = new ManualResetEventSlim(false);
            var writer = Task.Run(() =>
            {
                start.Wait();
                for (int i = 0; i < 500; i++)
                {
                    try { plot.Append(i * 0.5f); }
                    catch (ObjectDisposedException) { break; }
                }
            });
            var reader = Task.Run(() =>
            {
                start.Wait();
                for (int i = 0; i < 200; i++)
                {
                    try { _ = plot.GetLimits(); }
                    catch (ObjectDisposedException) { break; }
                }
            });
            var disposer = Task.Run(() =>
            {
                start.Wait();
                Thread.Yield();
                plot.Dispose();
            });

            start.Set();
            await Task.WhenAll(writer, reader, disposer);
        }
    }
}
