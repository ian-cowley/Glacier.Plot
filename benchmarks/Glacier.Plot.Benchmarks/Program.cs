namespace Glacier.Plot.Benchmarks;

using System;
using System.Diagnostics;
using BenchmarkDotNet.Running;
using Glacier.Plot.Decimation;

public static class Program
{
    public static void Main(string[] args)
    {
        if (args.Length > 0 && args[0].Equals("--bdn", StringComparison.OrdinalIgnoreCase))
        {
            BenchmarkRunner.Run<DecimationBenchmarks>();
            return;
        }

        bool runV2 = args.Length > 0 && args[0].Equals("--v2", StringComparison.OrdinalIgnoreCase);

        Console.WriteLine("================================================================================");
        Console.WriteLine(runV2
            ? "         GLACIER.PLOT v2.0.0 MULTI-BACKEND & RENDERING BENCHMARKS               "
            : "               GLACIER.PLOT HIGH-SPEED DECIMATION BENCHMARK                    ");
        Console.WriteLine("================================================================================");

        var bench = new DecimationBenchmarks();
        bench.Setup();

        // Warmup
        for (int i = 0; i < 5; i++)
        {
            bench.Lttb_100k();
            bench.Lttb_1M();
        }

        const int iters = 20;

        // 1. 100k points
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) bench.Lttb_100k();
        sw.Stop();
        double ms100k = sw.Elapsed.TotalMilliseconds / iters;
        Console.WriteLine($"  LTTB Decimation (100,000 pts -> 1,920 px):  {ms100k:F3} ms ({(0.1 / (ms100k / 1000)):F1} M pts/s)");

        // 2. 1M points
        sw.Restart();
        for (int i = 0; i < iters; i++) bench.Lttb_1M();
        sw.Stop();
        double ms1M = sw.Elapsed.TotalMilliseconds / iters;
        Console.WriteLine($"  LTTB Decimation (1,000,000 pts -> 1,920 px): {ms1M:F3} ms ({(1.0 / (ms1M / 1000)):F1} M pts/s)");

        // 3. 10M points
        sw.Restart();
        for (int i = 0; i < 5; i++) bench.Lttb_10M();
        sw.Stop();
        double ms10M = sw.Elapsed.TotalMilliseconds / 5;
        Console.WriteLine($"  LTTB Decimation (10,000,000 pts -> 1,920 px): {ms10M:F3} ms ({(10.0 / (ms10M / 1000)):F1} M pts/s)");

        // 4. MinMax 10M points
        sw.Restart();
        for (int i = 0; i < 10; i++) bench.MinMax_10M();
        sw.Stop();
        double msMinMax = sw.Elapsed.TotalMilliseconds / 10;
        Console.WriteLine($"  MinMax Decimation (10,000,000 pts -> 1,920 px): {msMinMax:F3} ms ({(10.0 / (msMinMax / 1000)):F1} M pts/s)");

        if (runV2)
        {
            RunV2Benchmarks();
        }
        else
        {
            RunGpuMinMaxBenchmark();
        }

        Console.WriteLine("================================================================================");
    }

    private static void RunV2Benchmarks()
    {
        Console.WriteLine("--------------------------------------------------------------------------------");
        Console.WriteLine($"  GPU Availability: NVIDIA={Glacier.Plot.Compute.GpuPlotAccelerator.IsNvidiaAvailable}, AMD={Glacier.Plot.Compute.GpuPlotAccelerator.IsAmdAvailable}, Vulkan={Glacier.Plot.Compute.GpuPlotAccelerator.IsVulkanAvailable}");

        const int pointCount = 1_000_000;
        const int targetWidth = 1_000;
        float[] xs = new float[pointCount];
        float[] ys = new float[pointCount];
        for (int i = 0; i < pointCount; i++)
        {
            xs[i] = i * 0.001f;
            ys[i] = MathF.Sin(i * 0.002f) + 0.5f * MathF.Cos(i * 0.007f);
        }

        float[] outX = new float[targetWidth * 2];
        float[] outY = new float[targetWidth * 2];

        try
        {
            BenchTarget("MinMaxDownsample (1M -> 2k)", Glacier.Plot.Core.GpuTarget.Cpu,
                t => Glacier.Plot.Compute.GpuPlotAccelerator.MinMaxDownsample(xs, ys, targetWidth, outX, outY, t), pointCount);

            if (Glacier.Plot.Compute.GpuPlotAccelerator.IsNvidiaAvailable)
            {
                BenchTarget("MinMaxDownsample (1M -> 2k)", Glacier.Plot.Core.GpuTarget.Nvidia,
                    t => Glacier.Plot.Compute.GpuPlotAccelerator.MinMaxDownsample(xs, ys, targetWidth, outX, outY, t), pointCount);
            }
            if (Glacier.Plot.Compute.GpuPlotAccelerator.IsAmdAvailable)
            {
                BenchTarget("MinMaxDownsample (1M -> 2k)", Glacier.Plot.Core.GpuTarget.Amd,
                    t => Glacier.Plot.Compute.GpuPlotAccelerator.MinMaxDownsample(xs, ys, targetWidth, outX, outY, t), pointCount);
            }
            if (Glacier.Plot.Compute.GpuPlotAccelerator.IsVulkanAvailable)
            {
                BenchTarget("MinMaxDownsample (1M -> 2k)", Glacier.Plot.Core.GpuTarget.Vulkan,
                    t => Glacier.Plot.Compute.GpuPlotAccelerator.MinMaxDownsample(xs, ys, targetWidth, outX, outY, t), pointCount);
            }

            // KDE 1D multi-backend
            const int kdeSamples = 100_000;
            const int kdeGrid = 256;
            float[] samples = xs.AsSpan(0, kdeSamples).ToArray();
            float[] grid = new float[kdeGrid];
            float[] kdeOut = new float[kdeGrid];
            for (int i = 0; i < kdeGrid; i++) grid[i] = i * (100f / kdeGrid);

            BenchTarget("EvaluateKde (100k x 256)", Glacier.Plot.Core.GpuTarget.Cpu,
                t => Glacier.Plot.Statistical.Compute.GpuStatsAccelerator.EvaluateKde(samples, grid, 1.5f, kdeOut, t), kdeSamples * kdeGrid, "evals/s");
            if (Glacier.Plot.Statistical.Compute.GpuStatsAccelerator.IsNvidiaAvailable)
            {
                BenchTarget("EvaluateKde (100k x 256)", Glacier.Plot.Core.GpuTarget.Nvidia,
                    t => Glacier.Plot.Statistical.Compute.GpuStatsAccelerator.EvaluateKde(samples, grid, 1.5f, kdeOut, t), kdeSamples * kdeGrid, "evals/s");
            }
            if (Glacier.Plot.Statistical.Compute.GpuStatsAccelerator.IsAmdAvailable)
            {
                BenchTarget("EvaluateKde (100k x 256)", Glacier.Plot.Core.GpuTarget.Amd,
                    t => Glacier.Plot.Statistical.Compute.GpuStatsAccelerator.EvaluateKde(samples, grid, 1.5f, kdeOut, t), kdeSamples * kdeGrid, "evals/s");
            }
            if (Glacier.Plot.Statistical.Compute.GpuStatsAccelerator.IsVulkanAvailable)
            {
                BenchTarget("EvaluateKde (100k x 256)", Glacier.Plot.Core.GpuTarget.Vulkan,
                    t => Glacier.Plot.Statistical.Compute.GpuStatsAccelerator.EvaluateKde(samples, grid, 1.5f, kdeOut, t), kdeSamples * kdeGrid, "evals/s");
            }
        }
        finally
        {
            Glacier.Plot.Compute.GpuPlotAccelerator.ReleaseGpuResources();
        }

        // SignalPlot.UpdateData in-place zero-alloc benchmark
        using var sigFig = new Glacier.Plot.Figures.Figure();
        float[] sigBuf = new float[100_000];
        Array.Copy(ys, sigBuf, 100_000);
        var sig = sigFig.PlotSignal(sigBuf.AsSpan());
        sig.UpdateData(sigBuf.AsSpan());
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        var swSig = Stopwatch.StartNew();
        for (int i = 0; i < 200; i++)
        {
            sig.UpdateData(sigBuf.AsSpan());
        }
        swSig.Stop();
        long allocAfter = GC.GetAllocatedBytesForCurrentThread();
        Console.WriteLine($"  SignalPlot.UpdateData (100k floats x 200): {(swSig.Elapsed.TotalMilliseconds / 200):F3} ms/op ({(allocAfter - allocBefore) / 200} B alloc/op)");

        // OHLC, Contour, Surface3D & Encoders (PNG, JPEG, WebP)
        var bars = new Glacier.Plot.Plottables.OhlcBar[250];
        for (int i = 0; i < bars.Length; i++)
        {
            float o = 100f + MathF.Sin(i * 0.1f) * 8f;
            float c = o + MathF.Cos(i * 0.25f) * 3f;
            bars[i] = new Glacier.Plot.Plottables.OhlcBar(i, o, MathF.Max(o, c) + 2f, MathF.Min(o, c) - 2f, c);
        }
        using var ohlcFig = new Glacier.Plot.Figures.Figure { Title = "OHLC" };
        ohlcFig.PlotOhlc(bars);
        MeasureRender("OHLC 250 bars -> PNG (1280x720)", () => ohlcFig.RenderToBytes(1280, 720));
        MeasureRender("OHLC 250 bars -> JPEG q90 (1280x720)", () => ohlcFig.RenderGlacierJpeg(1280, 720, 90));
        MeasureRender("OHLC 250 bars -> WebP lossless (1280x720)", () => ohlcFig.RenderGlacierWebp(1280, 720));

        float[] surfaceGrid = new float[48 * 48];
        for (int r = 0; r < 48; r++)
            for (int c = 0; c < 48; c++)
                surfaceGrid[r * 48 + c] = MathF.Sin(r * 0.18f) * MathF.Cos(c * 0.18f);

        using var contourFig = new Glacier.Plot.Figures.Figure { Title = "Contour" };
        contourFig.PlotContour(surfaceGrid, 48, 48, 12, Glacier.Plot.Plottables.ColorMap.Viridis);
        MeasureRender("ContourPlot 48x48 (12 levels) -> PNG (800x600)", () => contourFig.RenderToBytes(800, 600));

        using var surfFig = new Glacier.Plot.Figures.Figure { Title = "Surface3D" };
        surfFig.PlotSurface3D(surfaceGrid, 48, 48, Glacier.Plot.Plottables.ColorMap.Plasma);
        MeasureRender("Surface3DPlot 48x48 mesh -> PNG (800x600)", () => surfFig.RenderToBytes(800, 600));
    }

    private static void BenchTarget(
        string name,
        Glacier.Plot.Core.GpuTarget target,
        Action<Glacier.Plot.Core.GpuTarget> action,
        double itemsPerCall,
        string unit = "pts/s")
    {
        action(target);
        const int iters = 15;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) action(target);
        sw.Stop();
        double ms = sw.Elapsed.TotalMilliseconds / iters;
        double rateM = (itemsPerCall / 1_000_000.0) / (ms / 1000.0);
        Console.WriteLine($"  {name} [{target,-6}]: {ms:F3} ms ({rateM:F1} M {unit})");
    }

    private static void MeasureRender(string label, Func<byte[]> renderFn)
    {
        byte[] first = renderFn();
        const int iters = 10;
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) renderFn();
        sw.Stop();
        Console.WriteLine($"  {label}: {(sw.Elapsed.TotalMilliseconds / iters):F2} ms ({first.Length / 1024.0:F1} KB)");
    }

    private static void RunGpuMinMaxBenchmark()
    {
        const int pointCount = 1_000_000;
        const int targetWidth = 1_000; // outputs 2,000 points
        float[] xs = new float[pointCount];
        float[] ys = new float[pointCount];
        for (int i = 0; i < pointCount; i++)
        {
            xs[i] = i * 0.001f;
            ys[i] = MathF.Sin(i * 0.002f) + 0.5f * MathF.Cos(i * 0.007f);
        }

        float[] outX = new float[targetWidth * 2];
        float[] outY = new float[targetWidth * 2];

        try
        {
            Glacier.Plot.Compute.GpuPlotAccelerator.MinMaxDownsample(
                xs, ys, targetWidth, outX, outY, Glacier.Plot.Core.GpuTarget.Auto);

            const int iters = 20;
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < iters; i++)
            {
                Glacier.Plot.Compute.GpuPlotAccelerator.MinMaxDownsample(
                    xs, ys, targetWidth, outX, outY, Glacier.Plot.Core.GpuTarget.Auto);
            }
            sw.Stop();

            double ms = sw.Elapsed.TotalMilliseconds / iters;
            string backend = Glacier.Plot.Compute.GpuPlotAccelerator.IsNvidiaAvailable ? "GPU CUDA" : "CPU SIMD";
            Console.WriteLine($"  MinMaxDownsample (1,000,000 pts -> 2,000 px, {backend}): {ms:F3} ms ({(1.0 / (ms / 1000)):F1} M pts/s)");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"  MinMaxDownsample GPU skipped: {ex.Message}");
        }
        finally
        {
            Glacier.Plot.Compute.GpuPlotAccelerator.ReleaseGpuResources();
        }
    }
}
