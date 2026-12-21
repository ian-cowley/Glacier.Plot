// <copyright file="MetalPlotTests.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

namespace Glacier.Plot.Tests;

using System;
using Glacier.Plot.Compute;
using Glacier.Plot.Core;
using Glacier.Plot.Statistical.Compute;
using Xunit;
using Xunit.Abstractions;

[Collection("Gpu")]
public class MetalPlotTests
{
    private readonly ITestOutputHelper _output;

    public MetalPlotTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void MetalBackend_NonAppleIsolation_AndUnavailableScope_AreEnforced()
    {
        float[] x = [0f, 1f, 2f, 3f];
        float[] y = [1f, 3f, 2f, 4f];
        float[] outX = new float[8];
        float[] outY = new float[8];
        float[] grid = [0f, 1.5f, 3f];
        float[] out1D = new float[3];
        float[] out2D = new float[9];
        var conv = new CoordinateConverter(new PlotDimensions(400, 300), new AxisLimits(0, 4, 0, 4));

        if (!OperatingSystem.IsMacOS())
        {
            Assert.False(GpuPlotAccelerator.IsMetalAvailable);
            Assert.False(GpuStatsAccelerator.IsMetalAvailable);
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuPlotAccelerator.MinMaxDownsample(x, y, 2, outX, outY, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuPlotAccelerator.TransformCoordinates(x, y, outX, outY, conv, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuPlotAccelerator.ComputeBucketAverages(x, y, 2, outX, outY, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuStatsAccelerator.EvaluateKde(x, grid, 0.5f, out1D, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuStatsAccelerator.EvaluateKde2D(x, y, grid, grid, 0.5f, 0.5f, out2D, GpuTarget.Metal));
        }

        using (GpuPlotContext.BeginTestMetalUnavailableScope())
        {
            Assert.False(GpuPlotAccelerator.IsMetalAvailable);
            Assert.False(GpuStatsAccelerator.IsMetalAvailable);

            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuPlotAccelerator.MinMaxDownsample(x, y, 2, outX, outY, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuPlotAccelerator.TransformCoordinates(x, y, outX, outY, conv, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuPlotAccelerator.ComputeBucketAverages(x, y, 2, outX, outY, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuStatsAccelerator.EvaluateKde(x, grid, 0.5f, out1D, GpuTarget.Metal));
            Assert.Throws<PlatformNotSupportedException>(() =>
                GpuStatsAccelerator.EvaluateKde2D(x, y, grid, grid, 0.5f, 0.5f, out2D, GpuTarget.Metal));

            // GpuTarget.Auto must still succeed cleanly even with Metal disabled.
            int written = GpuPlotAccelerator.MinMaxDownsample(x, y, 2, outX, outY, GpuTarget.Auto);
            Assert.Equal(4, written);
        }
    }

    [Fact]
    [Trait("Hardware", "Metal")]
    public void MetalHardware_AllFiveKernels_MatchCpuReferenceParity()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        Assert.True(GpuPlotAccelerator.IsMetalAvailable, "Expected Apple Metal backend to be available on macOS.");
        Assert.True(GpuStatsAccelerator.IsMetalAvailable, "Expected Apple Metal stats backend to be available on macOS.");
        Assert.True(GpuPlotAccelerator.IsGpuAvailable);
        Assert.Equal(32UL, (ulong)MetalPlotContext.ThreadExecutionWidth);
        _output.WriteLine($"[METAL] device='{MetalPlotContext.DeviceName}', family={MetalPlotContext.HighestSupportedFamily}, threadExecutionWidth={MetalPlotContext.ThreadExecutionWidth}");

        // 1. plot_minmax_decimate_fp32
        const int totalPoints = 100_000;
        const int targetWidth = 1_000;
        const int targetPoints = targetWidth * 2;
        float[] x = new float[totalPoints];
        float[] y = new float[totalPoints];
        for (int i = 0; i < totalPoints; i++)
        {
            x[i] = i * 0.1f;
            y[i] = MathF.Sin(i * 0.05f) * 100.0f + (i % 17) * 2.0f;
        }

        float[] mmCpuX = new float[targetPoints];
        float[] mmCpuY = new float[targetPoints];
        float[] mmGpuX = new float[targetPoints];
        float[] mmGpuY = new float[targetPoints];
        int cpuWritten = GpuPlotAccelerator.MinMaxDownsample(x, y, targetWidth, mmCpuX, mmCpuY, GpuTarget.Cpu);
        int gpuWritten = GpuPlotAccelerator.MinMaxDownsample(x, y, targetWidth, mmGpuX, mmGpuY, GpuTarget.Metal);
        Assert.Equal(cpuWritten, gpuWritten);
        AssertParityPairs("plot_minmax_decimate_fp32", mmCpuX, mmCpuY, mmGpuX, mmGpuY);

        // 2. plot_transform_coords_fp32
        var conv = new CoordinateConverter(new PlotDimensions(1920, 1080, 80, 40, 40, 60), new AxisLimits(0, 10_000, -120, 140));
        float[] trCpuX = new float[totalPoints];
        float[] trCpuY = new float[totalPoints];
        float[] trGpuX = new float[totalPoints];
        float[] trGpuY = new float[totalPoints];
        GpuPlotAccelerator.TransformCoordinates(x, y, trCpuX, trCpuY, conv, GpuTarget.Cpu);
        GpuPlotAccelerator.TransformCoordinates(x, y, trGpuX, trGpuY, conv, GpuTarget.Metal);
        AssertParityPairs("plot_transform_coords_fp32", trCpuX, trCpuY, trGpuX, trGpuY);

        // 3. plot_lttb_bucket_averages_fp32 (Neumaier compensated FP32 vs CPU FP64 accumulation)
        const int numBuckets = 500;
        float[] avgCpuX = new float[numBuckets];
        float[] avgCpuY = new float[numBuckets];
        float[] avgGpuX = new float[numBuckets];
        float[] avgGpuY = new float[numBuckets];
        GpuPlotAccelerator.ComputeBucketAverages(x, y, numBuckets, avgCpuX, avgCpuY, GpuTarget.Cpu);
        GpuPlotAccelerator.ComputeBucketAverages(x, y, numBuckets, avgGpuX, avgGpuY, GpuTarget.Metal);
        AssertParityPairs("plot_lttb_bucket_averages_fp32", avgCpuX, avgCpuY, avgGpuX, avgGpuY);

        // 4. statsviz_kde_evaluate_fp32
        const int numSamples = 4_096;
        const int numGrid = 256;
        float[] samples = new float[numSamples];
        var rng = new Random(42);
        for (int i = 0; i < numSamples; i++)
        {
            float u1 = Math.Max((float)rng.NextDouble(), 1e-7f);
            float u2 = (float)rng.NextDouble();
            samples[i] = MathF.Sqrt(-2.0f * MathF.Log(u1)) * MathF.Cos(2.0f * MathF.PI * u2);
        }

        float[] grid = new float[numGrid];
        for (int i = 0; i < numGrid; i++)
            grid[i] = -4.0f + i * (8.0f / (numGrid - 1));

        float[] kde1Cpu = new float[numGrid];
        float[] kde1Gpu = new float[numGrid];
        GpuStatsAccelerator.EvaluateKde(samples, grid, 0.3f, kde1Cpu, GpuTarget.Cpu);
        GpuStatsAccelerator.EvaluateKde(samples, grid, 0.3f, kde1Gpu, GpuTarget.Metal);
        AssertParity("statsviz_kde_evaluate_fp32", kde1Cpu, kde1Gpu);

        // 5. statsviz_kde2d_evaluate_fp32
        const int numSamples2D = 1_024;
        const int nx = 32;
        const int ny = 24;
        float[] xs = new float[numSamples2D];
        float[] ys = new float[numSamples2D];
        for (int i = 0; i < numSamples2D; i++)
        {
            double u1 = Math.Max(rng.NextDouble(), 1e-7);
            double u2 = rng.NextDouble();
            double u3 = Math.Max(rng.NextDouble(), 1e-7);
            double u4 = rng.NextDouble();
            xs[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
            ys[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u3)) * Math.Cos(2.0 * Math.PI * u4));
        }

        float[] xGrid = new float[nx];
        float[] yGrid = new float[ny];
        for (int i = 0; i < nx; i++) xGrid[i] = -3f + i * (6f / (nx - 1));
        for (int i = 0; i < ny; i++) yGrid[i] = -3f + i * (6f / (ny - 1));

        float[] kde2Cpu = new float[nx * ny];
        float[] kde2Gpu = new float[nx * ny];
        GpuStatsAccelerator.EvaluateKde2D(xs, ys, xGrid, yGrid, 0.5f, 0.5f, kde2Cpu, GpuTarget.Cpu);
        GpuStatsAccelerator.EvaluateKde2D(xs, ys, xGrid, yGrid, 0.5f, 0.5f, kde2Gpu, GpuTarget.Metal);
        AssertParity("statsviz_kde2d_evaluate_fp32", kde2Cpu, kde2Gpu);

        Assert.True(MetalPlotContext.AllocatedSharedBufferCount >= 5);

        // Honest execution failure check
        using (GpuPlotContext.BeginTestExecutionFailureScope())
        {
            Assert.Throws<InvalidOperationException>(() =>
                GpuPlotAccelerator.MinMaxDownsample(x, y, targetWidth, mmGpuX, mmGpuY, GpuTarget.Metal));
            Assert.Throws<InvalidOperationException>(() =>
                GpuStatsAccelerator.EvaluateKde(samples, grid, 0.3f, kde1Gpu, GpuTarget.Metal));
        }

        // Release and re-initialize via GpuTarget.Auto
        GpuPlotAccelerator.ReleaseGpuResources();
        Assert.Equal(0, MetalPlotContext.AllocatedSharedBufferCount);

        float[] autoX = new float[targetPoints];
        float[] autoY = new float[targetPoints];
        int autoWritten = GpuPlotAccelerator.MinMaxDownsample(x, y, targetWidth, autoX, autoY, GpuTarget.Auto);
        Assert.Equal(targetPoints, autoWritten);
        Assert.True(MetalPlotContext.AllocatedSharedBufferCount >= 4);
    }

    private void AssertParityPairs(string kernel, ReadOnlySpan<float> refA, ReadOnlySpan<float> refB, ReadOnlySpan<float> gotA, ReadOnlySpan<float> gotB)
    {
        float[] expected = new float[refA.Length + refB.Length];
        float[] actual = new float[gotA.Length + gotB.Length];
        refA.CopyTo(expected);
        refB.CopyTo(expected.AsSpan(refA.Length));
        gotA.CopyTo(actual);
        gotB.CopyTo(actual.AsSpan(gotA.Length));
        AssertParity(kernel, expected, actual);
    }

    private void AssertParity(string kernel, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);

        double maxAbsErr = 0.0;
        double dot = 0.0;
        double normExp = 0.0;
        double normAct = 0.0;
        bool hasNonFinite = false;

        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i];
            float a = actual[i];
            if (!float.IsFinite(a) || !float.IsFinite(e))
            {
                hasNonFinite = true;
                continue;
            }

            double diff = Math.Abs((double)a - e);
            if (diff > maxAbsErr)
                maxAbsErr = diff;

            dot += (double)e * a;
            normExp += (double)e * e;
            normAct += (double)a * a;
        }

        double cosSim = (normExp == 0.0 && normAct == 0.0)
            ? 1.0
            : dot / (Math.Sqrt(normExp) * Math.Sqrt(normAct));

        _output.WriteLine($"[PARITY] {kernel}: maxAbsErr={maxAbsErr:E3}, cosSim={cosSim:F6}");

        Assert.False(hasNonFinite, $"Kernel '{kernel}' produced NaN or Inf values.");
        Assert.True(cosSim >= 0.9999, $"Kernel '{kernel}' cosine similarity {cosSim:F6} < 0.9999 (maxAbsErr={maxAbsErr:E3}).");
    }
}
