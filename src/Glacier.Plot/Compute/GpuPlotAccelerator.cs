// <copyright file="GpuPlotAccelerator.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Plot.Core;
using Glacier.Plot.Decimation;

namespace Glacier.Plot.Compute;

/// <summary>
/// Multi-backend hardware GPU and SIMD CPU accelerator for Glacier.Plot decimation and coordinate transforms.
/// Executes compute kernels across NVIDIA CUDA (PTX), AMD ROCm/HIP (COv5 HSACO via <see cref="AmdRdnaEngine"/>),
/// universal Vulkan 1.1–1.3+ compute (SPIR-V via <see cref="VulkanEngine"/>), and Apple Silicon Metal
/// (MSL via <see cref="MetalDriver.NativeRuntime"/>) using <c>Glacier.Gpu 2.0.0</c>,
/// with multi-core AVX-512 / AVX2 / AdvSimd SIMD kernels on CPU hosts.
/// </summary>
public static unsafe class GpuPlotAccelerator
{
    /// <summary>Gets whether NVIDIA CUDA PTX hardware acceleration is initialized and available.</summary>
    public static bool IsNvidiaAvailable => GpuPlotContext.IsNvidiaAvailable;

    /// <summary>Gets whether AMD ROCm/HIP (or AMD hardware Vulkan) GPU kernel offload is available.</summary>
    public static bool IsAmdAvailable => GpuPlotContext.IsAmdAvailable;

    /// <summary>Gets whether universal hardware Vulkan compute kernel offload is available.</summary>
    public static bool IsVulkanAvailable => GpuPlotContext.IsVulkanAvailable;

    /// <summary>Gets whether Apple Silicon Metal compute kernel offload is available.</summary>
    public static bool IsMetalAvailable => GpuPlotContext.IsMetalAvailable;

    /// <summary>Gets whether any bare-metal GPU kernel acceleration backend is available.</summary>
    public static bool IsGpuAvailable => GpuPlotContext.IsGpuAvailable;

    /// <summary>
    /// Releases all pooled CUDA, AMD HIP, Vulkan, and Apple Metal buffers, streams, pipelines, loaded modules,
    /// and active device contexts. Safe to call multiple times; subsequent GPU calls re-initialize cleanly.
    /// </summary>
    public static void ReleaseGpuResources() => GpuPlotContext.ReleaseGpuResources();

    #region Min-Max Decimation

    public static int MinMaxDownsample(
        ReadOnlySpan<float> xValues,
        ReadOnlySpan<float> yValues,
        int targetPixelWidth,
        Span<float> outX,
        Span<float> outY,
        GpuTarget target = GpuTarget.Auto)
    {
        GpuPlotContext.ValidateTarget(target);
        if (targetPixelWidth <= 0) throw new ArgumentOutOfRangeException(nameof(targetPixelWidth));
        if (xValues.Length != yValues.Length) throw new ArgumentException("X and Y length mismatch");

        int totalPoints = xValues.Length;
        if (totalPoints == 0) return 0;

        int targetPoints = checked(targetPixelWidth * 2);
        if (totalPoints <= targetPoints)
        {
            if (outX.Length < totalPoints || outY.Length < totalPoints)
                throw new ArgumentException("Output buffers too small.");
            xValues.CopyTo(outX[..totalPoints]);
            yValues.CopyTo(outY[..totalPoints]);
            return totalPoints;
        }

        if (outX.Length < targetPoints || outY.Length < targetPoints)
            throw new ArgumentException("Output buffers too small.");

        float bucketSize = (float)totalPoints / targetPixelWidth;

        switch (target)
        {
            case GpuTarget.Nvidia:
                if (TryExecuteCudaMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints))
                    return targetPoints;
                if (!IsNvidiaAvailable)
                    throw new PlatformNotSupportedException("NVIDIA CUDA backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("NVIDIA CUDA execution failed for GpuPlotAccelerator.MinMaxDownsample.");

            case GpuTarget.Amd:
                if (TryExecuteAmdMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints))
                    return targetPoints;
                if (!IsAmdAvailable)
                    throw new PlatformNotSupportedException("AMD ROCm/HIP backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("AMD GPU execution failed for GpuPlotAccelerator.MinMaxDownsample.");

            case GpuTarget.Vulkan:
                if (TryExecuteVulkanMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints, preferAmd: false))
                    return targetPoints;
                if (!IsVulkanAvailable)
                    throw new PlatformNotSupportedException("Hardware Vulkan compute backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Vulkan compute execution failed for GpuPlotAccelerator.MinMaxDownsample.");

            case GpuTarget.Metal:
                if (TryExecuteMetalMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints))
                    return targetPoints;
                if (!IsMetalAvailable)
                    throw new PlatformNotSupportedException("Apple Metal backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Apple Metal execution failed for GpuPlotAccelerator.MinMaxDownsample.");

            case GpuTarget.Auto when totalPoints >= 32768:
                if (OperatingSystem.IsMacOS() && IsMetalAvailable && TryExecuteMetalMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints))
                    return targetPoints;
                if (IsNvidiaAvailable && TryExecuteCudaMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints))
                    return targetPoints;
                if (IsAmdAvailable && TryExecuteAmdMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints))
                    return targetPoints;
                if (IsVulkanAvailable && TryExecuteVulkanMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints, preferAmd: false))
                    return targetPoints;
                break;
        }

        return MinMaxKernelsFallback(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints);
    }

    private static int MinMaxKernelsFallback(
        ReadOnlySpan<float> xValues,
        ReadOnlySpan<float> yValues,
        int targetPixelWidth,
        Span<float> outX,
        Span<float> outY,
        float bucketSize,
        int totalPoints)
    {
        fixed (float* pX = xValues, pY = yValues, pOutX = outX, pOutY = outY)
        {
            float* px = pX; float* py = pY; float* pox = pOutX; float* poy = pOutY;
            Parallel.For(0, targetPixelWidth, bucket =>
            {
                int start = (int)(bucket * bucketSize);
                int end = Math.Min((int)((bucket + 1) * bucketSize), totalPoints);
                if (start >= end) return;

                MinMaxKernels.FindBucketMinMax(py, start, end, out float minVal, out float maxVal, out int minIdx, out int maxIdx);

                int outIdx = bucket * 2;
                if (minIdx <= maxIdx)
                {
                    pox[outIdx] = px[minIdx];
                    poy[outIdx] = minVal;
                    pox[outIdx + 1] = px[maxIdx];
                    poy[outIdx + 1] = maxVal;
                }
                else
                {
                    pox[outIdx] = px[maxIdx];
                    poy[outIdx] = maxVal;
                    pox[outIdx + 1] = px[minIdx];
                    poy[outIdx + 1] = minVal;
                }
            });
        }
        return targetPixelWidth * 2;
    }

    #endregion

    #region 2D Coordinate Transformation

    public static void TransformCoordinates(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        Span<float> xOut,
        Span<float> yOut,
        in CoordinateConverter converter,
        GpuTarget target = GpuTarget.Auto)
    {
        GpuPlotContext.ValidateTarget(target);
        int n = xIn.Length;
        if (yIn.Length < n || xOut.Length < n || yOut.Length < n)
            throw new ArgumentException("Buffer lengths mismatch");
        if (n == 0) return;

        float xMin = (float)converter.Limits.XMin;
        float yMin = (float)converter.Limits.YMin;
        float pxPerX = (float)converter.PxPerUnitX;
        float pxPerY = (float)converter.PxPerUnitY;
        float dataLeft = converter.Dimensions.DataLeft;
        float dataBottom = converter.Dimensions.DataBottom;

        switch (target)
        {
            case GpuTarget.Nvidia:
                if (TryExecuteCudaTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom))
                    return;
                if (!IsNvidiaAvailable)
                    throw new PlatformNotSupportedException("NVIDIA CUDA backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("NVIDIA CUDA execution failed for GpuPlotAccelerator.TransformCoordinates.");

            case GpuTarget.Amd:
                if (TryExecuteAmdTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom))
                    return;
                if (!IsAmdAvailable)
                    throw new PlatformNotSupportedException("AMD ROCm/HIP backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("AMD GPU execution failed for GpuPlotAccelerator.TransformCoordinates.");

            case GpuTarget.Vulkan:
                if (TryExecuteVulkanTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom, preferAmd: false))
                    return;
                if (!IsVulkanAvailable)
                    throw new PlatformNotSupportedException("Hardware Vulkan compute backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Vulkan compute execution failed for GpuPlotAccelerator.TransformCoordinates.");

            case GpuTarget.Metal:
                if (TryExecuteMetalTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom))
                    return;
                if (!IsMetalAvailable)
                    throw new PlatformNotSupportedException("Apple Metal backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Apple Metal execution failed for GpuPlotAccelerator.TransformCoordinates.");

            case GpuTarget.Auto when n >= 65536:
                if (OperatingSystem.IsMacOS() && IsMetalAvailable && TryExecuteMetalTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom))
                    return;
                if (IsNvidiaAvailable && TryExecuteCudaTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom))
                    return;
                if (IsAmdAvailable && TryExecuteAmdTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom))
                    return;
                if (IsVulkanAvailable && TryExecuteVulkanTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom, preferAmd: false))
                    return;
                break;
        }

        // SIMD AVX-512 / AVX2 CPU Fallback
        fixed (float* pXIn = xIn, pYIn = yIn, pXOut = xOut, pYOut = yOut)
        {
            float* pxin = pXIn; float* pyin = pYIn; float* pxout = pXOut; float* pyout = pYOut;
            Parallel.For(0, (n + 1023) / 1024, chunk =>
            {
                int start = chunk * 1024;
                int end = Math.Min(start + 1024, n);
                int i = start;

                if (Vector512.IsHardwareAccelerated && end - i >= Vector512<float>.Count)
                {
                    int step = Vector512<float>.Count;
                    int limit = end - step;
                    var vxMin = Vector512.Create(xMin);
                    var vyMin = Vector512.Create(yMin);
                    var vpxPerX = Vector512.Create(pxPerX);
                    var vpxPerY = Vector512.Create(pxPerY);
                    var vdataLeft = Vector512.Create(dataLeft);
                    var vdataBottom = Vector512.Create(dataBottom);

                    while (i <= limit)
                    {
                        var vx = Vector512.Load(pxin + i);
                        var vy = Vector512.Load(pyin + i);
                        var rx = Vector512.FusedMultiplyAdd(vx - vxMin, vpxPerX, vdataLeft);
                        var ry = vdataBottom - (vy - vyMin) * vpxPerY;
                        rx.Store(pxout + i);
                        ry.Store(pyout + i);
                        i += step;
                    }
                }
                else if (Vector256.IsHardwareAccelerated && end - i >= Vector256<float>.Count)
                {
                    int step = Vector256<float>.Count;
                    int limit = end - step;
                    var vxMin = Vector256.Create(xMin);
                    var vyMin = Vector256.Create(yMin);
                    var vpxPerX = Vector256.Create(pxPerX);
                    var vpxPerY = Vector256.Create(pxPerY);
                    var vdataLeft = Vector256.Create(dataLeft);
                    var vdataBottom = Vector256.Create(dataBottom);

                    while (i <= limit)
                    {
                        var vx = Vector256.Load(pxin + i);
                        var vy = Vector256.Load(pyin + i);
                        var rx = (vx - vxMin) * vpxPerX + vdataLeft;
                        var ry = vdataBottom - (vy - vyMin) * vpxPerY;
                        rx.Store(pxout + i);
                        ry.Store(pyout + i);
                        i += step;
                    }
                }

                for (; i < end; i++)
                {
                    pxout[i] = dataLeft + (pxin[i] - xMin) * pxPerX;
                    pyout[i] = dataBottom - (pyin[i] - yMin) * pxPerY;
                }
            });
        }
    }

    #endregion

    #region Bucket Averages for LTTB

    public static void ComputeBucketAverages(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        int numBuckets,
        Span<float> avgX,
        Span<float> avgY,
        GpuTarget target = GpuTarget.Auto)
    {
        GpuPlotContext.ValidateTarget(target);
        if (numBuckets <= 0) throw new ArgumentOutOfRangeException(nameof(numBuckets));

        int totalPoints = xIn.Length;
        if (yIn.Length < totalPoints || avgX.Length < numBuckets || avgY.Length < numBuckets)
            throw new ArgumentException("Buffer lengths mismatch");
        if (totalPoints == 0)
        {
            avgX[..numBuckets].Clear();
            avgY[..numBuckets].Clear();
            return;
        }

        float bucketSize = (float)totalPoints / numBuckets;

        switch (target)
        {
            case GpuTarget.Nvidia:
                if (TryExecuteCudaBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize))
                    return;
                if (!IsNvidiaAvailable)
                    throw new PlatformNotSupportedException("NVIDIA CUDA backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("NVIDIA CUDA execution failed for GpuPlotAccelerator.ComputeBucketAverages.");

            case GpuTarget.Amd:
                if (TryExecuteAmdBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize))
                    return;
                if (!IsAmdAvailable)
                    throw new PlatformNotSupportedException("AMD ROCm/HIP backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("AMD GPU execution failed for GpuPlotAccelerator.ComputeBucketAverages.");

            case GpuTarget.Vulkan:
                if (TryExecuteVulkanBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize, preferAmd: false))
                    return;
                if (!IsVulkanAvailable)
                    throw new PlatformNotSupportedException("Hardware Vulkan compute backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Vulkan compute execution failed for GpuPlotAccelerator.ComputeBucketAverages.");

            case GpuTarget.Metal:
                if (TryExecuteMetalBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize))
                    return;
                if (!IsMetalAvailable)
                    throw new PlatformNotSupportedException("Apple Metal backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Apple Metal execution failed for GpuPlotAccelerator.ComputeBucketAverages.");

            case GpuTarget.Auto when totalPoints >= 65536:
                if (OperatingSystem.IsMacOS() && IsMetalAvailable && TryExecuteMetalBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize))
                    return;
                if (IsNvidiaAvailable && TryExecuteCudaBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize))
                    return;
                if (IsAmdAvailable && TryExecuteAmdBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize))
                    return;
                if (IsVulkanAvailable && TryExecuteVulkanBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize, preferAmd: false))
                    return;
                break;
        }

        // SIMD AVX-512 / AVX2 CPU Fallback with double-precision widened accumulation
        fixed (float* pX = xIn, pY = yIn, pAvgX = avgX, pAvgY = avgY)
        {
            float* px = pX; float* py = pY; float* pax = pAvgX; float* pay = pAvgY;
            Parallel.For(0, numBuckets, b =>
            {
                int start = (int)(b * bucketSize);
                int end = Math.Min((int)((b + 1) * bucketSize), totalPoints);
                int count = end - start;
                if (count <= 0)
                {
                    pax[b] = 0f;
                    pay[b] = 0f;
                    return;
                }

                double sumX = 0.0;
                double sumY = 0.0;
                int i = start;

                if (Vector512.IsHardwareAccelerated && count >= 16)
                {
                    var vSumX0 = Vector512<double>.Zero;
                    var vSumX1 = Vector512<double>.Zero;
                    var vSumY0 = Vector512<double>.Zero;
                    var vSumY1 = Vector512<double>.Zero;
                    int limit = end - 16;
                    for (; i <= limit; i += 16)
                    {
                        var (lx, ux) = Vector512.Widen(Vector512.Load(px + i));
                        var (ly, uy) = Vector512.Widen(Vector512.Load(py + i));
                        vSumX0 += lx;
                        vSumX1 += ux;
                        vSumY0 += ly;
                        vSumY1 += uy;
                    }
                    sumX += Vector512.Sum(vSumX0 + vSumX1);
                    sumY += Vector512.Sum(vSumY0 + vSumY1);
                }
                else if (Vector256.IsHardwareAccelerated && count >= 8)
                {
                    var vSumX0 = Vector256<double>.Zero;
                    var vSumX1 = Vector256<double>.Zero;
                    var vSumY0 = Vector256<double>.Zero;
                    var vSumY1 = Vector256<double>.Zero;
                    int limit = end - 8;
                    for (; i <= limit; i += 8)
                    {
                        var (lx, ux) = Vector256.Widen(Vector256.Load(px + i));
                        var (ly, uy) = Vector256.Widen(Vector256.Load(py + i));
                        vSumX0 += lx;
                        vSumX1 += ux;
                        vSumY0 += ly;
                        vSumY1 += uy;
                    }
                    sumX += Vector256.Sum(vSumX0 + vSumX1);
                    sumY += Vector256.Sum(vSumY0 + vSumY1);
                }

                for (; i < end; i++)
                {
                    sumX += px[i];
                    sumY += py[i];
                }
                pax[b] = (float)(sumX / count);
                pay[b] = (float)(sumY / count);
            });
        }
    }

    #endregion

    #region NVIDIA CUDA Dispatch (Glacier.Gpu GpuBuffer<float> + DeviceSync)

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteCudaMinMax(
        ReadOnlySpan<float> xValues,
        ReadOnlySpan<float> yValues,
        int targetPixelWidth,
        Span<float> outX,
        Span<float> outY,
        float bucketSize,
        int totalPoints,
        int targetPoints)
    {
        if (!GpuPlotContext.TryEnterNvidiaExecutionReadLock())
            return false;

        try
        {
            if (GpuPlotContext.MinMaxFn == IntPtr.Zero)
                return false;
            if (!GpuPlotContext.CheckCuda(CuDriver.CtxSetCurrent(GpuPlotContext.ContextHandle), "CtxSetCurrent"))
                return false;

            var slot = GpuPlotContext.RentCudaSlot();
            if (slot == null)
                return false;

            bool poison = false;
            try
            {
                if (!slot.EnsureBuffers(totalPoints, totalPoints, targetPoints, targetPoints))
                {
                    poison = true;
                    return false;
                }

                slot.B0!.CopyFromHost(xValues[..totalPoints], 0, slot.Stream);
                slot.B1!.CopyFromHost(yValues[..totalPoints], 0, slot.Stream);

                IntPtr dInX = slot.B0.DevicePointer;
                IntPtr dInY = slot.B1.DevicePointer;
                IntPtr dOutX = slot.B2!.DevicePointer;
                IntPtr dOutY = slot.B3!.DevicePointer;

                void** pArgs = stackalloc void*[7];
                pArgs[0] = &dInX;
                pArgs[1] = &dInY;
                pArgs[2] = &dOutX;
                pArgs[3] = &dOutY;
                pArgs[4] = &totalPoints;
                pArgs[5] = &targetPixelWidth;
                pArgs[6] = &bucketSize;

                uint blockSize = 256;
                uint gridSize = (uint)(((long)targetPixelWidth + blockSize - 1) / blockSize);

                if (!GpuPlotContext.CheckCuda(
                    CuDriver.LaunchKernel(
                        GpuPlotContext.MinMaxFn,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        0, slot.Stream,
                        (IntPtr)pArgs,
                        IntPtr.Zero),
                    "LaunchKernel(plot_minmax_decimate_fp32)"))
                {
                    poison = true;
                    return false;
                }

                slot.B2.CopyToHost(outX[..targetPoints], 0, slot.Stream);
                slot.B3.CopyToHost(outY[..targetPoints], 0, slot.Stream);
                DeviceSync.SynchronizeCuda(slot.Stream);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                poison = true;
                Trace.TraceWarning($"Glacier.Plot CUDA MinMax execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                GpuPlotContext.ReturnCudaSlot(slot, poison);
            }
        }
        finally
        {
            GpuPlotContext.ExitNvidiaExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteCudaTransformCoords(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        Span<float> xOut,
        Span<float> yOut,
        int n,
        float xMin,
        float yMin,
        float pxPerX,
        float pxPerY,
        float dataLeft,
        float dataBottom)
    {
        if (!GpuPlotContext.TryEnterNvidiaExecutionReadLock())
            return false;

        try
        {
            if (GpuPlotContext.TransformCoordsFn == IntPtr.Zero)
                return false;
            if (!GpuPlotContext.CheckCuda(CuDriver.CtxSetCurrent(GpuPlotContext.ContextHandle), "CtxSetCurrent"))
                return false;

            var slot = GpuPlotContext.RentCudaSlot();
            if (slot == null)
                return false;

            bool poison = false;
            try
            {
                if (!slot.EnsureBuffers(n, n, n, n))
                {
                    poison = true;
                    return false;
                }

                slot.B0!.CopyFromHost(xIn[..n], 0, slot.Stream);
                slot.B1!.CopyFromHost(yIn[..n], 0, slot.Stream);

                IntPtr dInX = slot.B0.DevicePointer;
                IntPtr dInY = slot.B1.DevicePointer;
                IntPtr dOutX = slot.B2!.DevicePointer;
                IntPtr dOutY = slot.B3!.DevicePointer;

                void** pArgs = stackalloc void*[11];
                pArgs[0] = &dInX;
                pArgs[1] = &dInY;
                pArgs[2] = &dOutX;
                pArgs[3] = &dOutY;
                pArgs[4] = &n;
                pArgs[5] = &xMin;
                pArgs[6] = &yMin;
                pArgs[7] = &pxPerX;
                pArgs[8] = &pxPerY;
                pArgs[9] = &dataLeft;
                pArgs[10] = &dataBottom;

                uint blockSize = 256;
                uint itemsPerBlock = blockSize * 4;
                uint gridSize = (uint)(((long)n + itemsPerBlock - 1) / itemsPerBlock);

                if (!GpuPlotContext.CheckCuda(
                    CuDriver.LaunchKernel(
                        GpuPlotContext.TransformCoordsFn,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        0, slot.Stream,
                        (IntPtr)pArgs,
                        IntPtr.Zero),
                    "LaunchKernel(plot_transform_coords_fp32)"))
                {
                    poison = true;
                    return false;
                }

                slot.B2.CopyToHost(xOut[..n], 0, slot.Stream);
                slot.B3.CopyToHost(yOut[..n], 0, slot.Stream);
                DeviceSync.SynchronizeCuda(slot.Stream);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                poison = true;
                Trace.TraceWarning($"Glacier.Plot CUDA TransformCoordinates execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                GpuPlotContext.ReturnCudaSlot(slot, poison);
            }
        }
        finally
        {
            GpuPlotContext.ExitNvidiaExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteCudaBucketAvgs(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        int numBuckets,
        Span<float> avgX,
        Span<float> avgY,
        int totalPoints,
        float bucketSize)
    {
        if (!GpuPlotContext.TryEnterNvidiaExecutionReadLock())
            return false;

        try
        {
            if (GpuPlotContext.BucketAvgsFn == IntPtr.Zero)
                return false;
            if (!GpuPlotContext.CheckCuda(CuDriver.CtxSetCurrent(GpuPlotContext.ContextHandle), "CtxSetCurrent"))
                return false;

            var slot = GpuPlotContext.RentCudaSlot();
            if (slot == null)
                return false;

            bool poison = false;
            try
            {
                if (!slot.EnsureBuffers(totalPoints, totalPoints, numBuckets, numBuckets))
                {
                    poison = true;
                    return false;
                }

                slot.B0!.CopyFromHost(xIn[..totalPoints], 0, slot.Stream);
                slot.B1!.CopyFromHost(yIn[..totalPoints], 0, slot.Stream);

                IntPtr dInX = slot.B0.DevicePointer;
                IntPtr dInY = slot.B1.DevicePointer;
                IntPtr dOutX = slot.B2!.DevicePointer;
                IntPtr dOutY = slot.B3!.DevicePointer;

                void** pArgs = stackalloc void*[7];
                pArgs[0] = &dInX;
                pArgs[1] = &dInY;
                pArgs[2] = &dOutX;
                pArgs[3] = &dOutY;
                pArgs[4] = &totalPoints;
                pArgs[5] = &numBuckets;
                pArgs[6] = &bucketSize;

                uint blockSize = 256;
                uint gridSize = (uint)(((long)numBuckets + blockSize - 1) / blockSize);

                if (!GpuPlotContext.CheckCuda(
                    CuDriver.LaunchKernel(
                        GpuPlotContext.BucketAvgsFn,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        0, slot.Stream,
                        (IntPtr)pArgs,
                        IntPtr.Zero),
                    "LaunchKernel(plot_lttb_bucket_averages_fp32)"))
                {
                    poison = true;
                    return false;
                }

                slot.B2.CopyToHost(avgX[..numBuckets], 0, slot.Stream);
                slot.B3.CopyToHost(avgY[..numBuckets], 0, slot.Stream);
                DeviceSync.SynchronizeCuda(slot.Stream);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                poison = true;
                Trace.TraceWarning($"Glacier.Plot CUDA ComputeBucketAverages execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                GpuPlotContext.ReturnCudaSlot(slot, poison);
            }
        }
        finally
        {
            GpuPlotContext.ExitNvidiaExecutionReadLock();
        }
    }

    #endregion

    #region AMD ROCm/HIP Dispatch (with AMD Vulkan Fallback)

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteAmdMinMax(
        ReadOnlySpan<float> xValues,
        ReadOnlySpan<float> yValues,
        int targetPixelWidth,
        Span<float> outX,
        Span<float> outY,
        float bucketSize,
        int totalPoints,
        int targetPoints)
    {
        if (GpuPlotContext.TryEnterHipExecutionReadLock(out AmdRdnaEngine? engine, out GpuBufferPool<float>? pool))
        {
            try
            {
                if (engine == null || pool == null || GpuPlotContext.HipMinMaxFn == IntPtr.Zero)
                    return false;

                var slot = GpuPlotContext.RentHipSlot();
                if (slot == null)
                    return false;

                bool poison = false;
                GpuBuffer<float>? bInX = null, bInY = null, bOutX = null, bOutY = null;
                try
                {
                    bInX = pool.Rent(totalPoints);
                    bInY = pool.Rent(totalPoints);
                    bOutX = pool.Rent(targetPoints);
                    bOutY = pool.Rent(targetPoints);

                    bInX.CopyFromHost(xValues[..totalPoints], 0, slot.Stream);
                    bInY.CopyFromHost(yValues[..totalPoints], 0, slot.Stream);

                    IntPtr dInX = bInX.DevicePointer;
                    IntPtr dInY = bInY.DevicePointer;
                    IntPtr dOutX = bOutX.DevicePointer;
                    IntPtr dOutY = bOutY.DevicePointer;

                    Span<IntPtr> kParams = stackalloc IntPtr[7];
                    kParams[0] = (IntPtr)(&dInX);
                    kParams[1] = (IntPtr)(&dInY);
                    kParams[2] = (IntPtr)(&dOutX);
                    kParams[3] = (IntPtr)(&dOutY);
                    kParams[4] = (IntPtr)(&totalPoints);
                    kParams[5] = (IntPtr)(&targetPixelWidth);
                    kParams[6] = (IntPtr)(&bucketSize);

                    uint blockSize = 256;
                    uint gridSize = (uint)(((long)targetPixelWidth + blockSize - 1) / blockSize);
                    engine.LaunchKernel(GpuPlotContext.HipMinMaxFn, gridSize, 1, 1, blockSize, 1, 1, 0, slot.Stream, kParams);

                    bOutX.CopyToHost(outX[..targetPoints], 0, slot.Stream);
                    bOutY.CopyToHost(outY[..targetPoints], 0, slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, engine.DeviceOrdinal);
                    return true;
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    poison = true;
                    Trace.TraceWarning($"Glacier.Plot HIP MinMax execution failed: {ex.GetType().Name}: {ex.Message}");
                    return false;
                }
                finally
                {
                    pool.Return(bInX);
                    pool.Return(bInY);
                    pool.Return(bOutX);
                    pool.Return(bOutY);
                    GpuPlotContext.ReturnHipSlot(slot, poison);
                }
            }
            finally
            {
                GpuPlotContext.ExitHipExecutionReadLock();
            }
        }

        return TryExecuteVulkanMinMax(xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints, preferAmd: true);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteAmdTransformCoords(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        Span<float> xOut,
        Span<float> yOut,
        int n,
        float xMin,
        float yMin,
        float pxPerX,
        float pxPerY,
        float dataLeft,
        float dataBottom)
    {
        if (GpuPlotContext.TryEnterHipExecutionReadLock(out AmdRdnaEngine? engine, out GpuBufferPool<float>? pool))
        {
            try
            {
                if (engine == null || pool == null || GpuPlotContext.HipTransformCoordsFn == IntPtr.Zero)
                    return false;

                var slot = GpuPlotContext.RentHipSlot();
                if (slot == null)
                    return false;

                bool poison = false;
                GpuBuffer<float>? bInX = null, bInY = null, bOutX = null, bOutY = null;
                try
                {
                    bInX = pool.Rent(n);
                    bInY = pool.Rent(n);
                    bOutX = pool.Rent(n);
                    bOutY = pool.Rent(n);

                    bInX.CopyFromHost(xIn[..n], 0, slot.Stream);
                    bInY.CopyFromHost(yIn[..n], 0, slot.Stream);

                    IntPtr dInX = bInX.DevicePointer;
                    IntPtr dInY = bInY.DevicePointer;
                    IntPtr dOutX = bOutX.DevicePointer;
                    IntPtr dOutY = bOutY.DevicePointer;

                    Span<IntPtr> kParams = stackalloc IntPtr[11];
                    kParams[0] = (IntPtr)(&dInX);
                    kParams[1] = (IntPtr)(&dInY);
                    kParams[2] = (IntPtr)(&dOutX);
                    kParams[3] = (IntPtr)(&dOutY);
                    kParams[4] = (IntPtr)(&n);
                    kParams[5] = (IntPtr)(&xMin);
                    kParams[6] = (IntPtr)(&yMin);
                    kParams[7] = (IntPtr)(&pxPerX);
                    kParams[8] = (IntPtr)(&pxPerY);
                    kParams[9] = (IntPtr)(&dataLeft);
                    kParams[10] = (IntPtr)(&dataBottom);

                    uint blockSize = 256;
                    uint itemsPerBlock = blockSize * 4;
                    uint gridSize = (uint)(((long)n + itemsPerBlock - 1) / itemsPerBlock);
                    engine.LaunchKernel(GpuPlotContext.HipTransformCoordsFn, gridSize, 1, 1, blockSize, 1, 1, 0, slot.Stream, kParams);

                    bOutX.CopyToHost(xOut[..n], 0, slot.Stream);
                    bOutY.CopyToHost(yOut[..n], 0, slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, engine.DeviceOrdinal);
                    return true;
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    poison = true;
                    Trace.TraceWarning($"Glacier.Plot HIP TransformCoordinates execution failed: {ex.GetType().Name}: {ex.Message}");
                    return false;
                }
                finally
                {
                    pool.Return(bInX);
                    pool.Return(bInY);
                    pool.Return(bOutX);
                    pool.Return(bOutY);
                    GpuPlotContext.ReturnHipSlot(slot, poison);
                }
            }
            finally
            {
                GpuPlotContext.ExitHipExecutionReadLock();
            }
        }

        return TryExecuteVulkanTransformCoords(xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom, preferAmd: true);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteAmdBucketAvgs(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        int numBuckets,
        Span<float> avgX,
        Span<float> avgY,
        int totalPoints,
        float bucketSize)
    {
        if (GpuPlotContext.TryEnterHipExecutionReadLock(out AmdRdnaEngine? engine, out GpuBufferPool<float>? pool))
        {
            try
            {
                if (engine == null || pool == null || GpuPlotContext.HipBucketAvgsFn == IntPtr.Zero)
                    return false;

                var slot = GpuPlotContext.RentHipSlot();
                if (slot == null)
                    return false;

                bool poison = false;
                GpuBuffer<float>? bInX = null, bInY = null, bOutX = null, bOutY = null;
                try
                {
                    bInX = pool.Rent(totalPoints);
                    bInY = pool.Rent(totalPoints);
                    bOutX = pool.Rent(numBuckets);
                    bOutY = pool.Rent(numBuckets);

                    bInX.CopyFromHost(xIn[..totalPoints], 0, slot.Stream);
                    bInY.CopyFromHost(yIn[..totalPoints], 0, slot.Stream);

                    IntPtr dInX = bInX.DevicePointer;
                    IntPtr dInY = bInY.DevicePointer;
                    IntPtr dOutX = bOutX.DevicePointer;
                    IntPtr dOutY = bOutY.DevicePointer;

                    Span<IntPtr> kParams = stackalloc IntPtr[7];
                    kParams[0] = (IntPtr)(&dInX);
                    kParams[1] = (IntPtr)(&dInY);
                    kParams[2] = (IntPtr)(&dOutX);
                    kParams[3] = (IntPtr)(&dOutY);
                    kParams[4] = (IntPtr)(&totalPoints);
                    kParams[5] = (IntPtr)(&numBuckets);
                    kParams[6] = (IntPtr)(&bucketSize);

                    uint blockSize = 256;
                    uint gridSize = (uint)(((long)numBuckets + blockSize - 1) / blockSize);
                    engine.LaunchKernel(GpuPlotContext.HipBucketAvgsFn, gridSize, 1, 1, blockSize, 1, 1, 0, slot.Stream, kParams);

                    bOutX.CopyToHost(avgX[..numBuckets], 0, slot.Stream);
                    bOutY.CopyToHost(avgY[..numBuckets], 0, slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, engine.DeviceOrdinal);
                    return true;
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    poison = true;
                    Trace.TraceWarning($"Glacier.Plot HIP ComputeBucketAverages execution failed: {ex.GetType().Name}: {ex.Message}");
                    return false;
                }
                finally
                {
                    pool.Return(bInX);
                    pool.Return(bInY);
                    pool.Return(bOutX);
                    pool.Return(bOutY);
                    GpuPlotContext.ReturnHipSlot(slot, poison);
                }
            }
            finally
            {
                GpuPlotContext.ExitHipExecutionReadLock();
            }
        }

        return TryExecuteVulkanBucketAvgs(xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize, preferAmd: true);
    }

    #endregion

    #region Universal Vulkan 1.1-1.3+ Compute Dispatch

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteVulkanMinMax(
        ReadOnlySpan<float> xValues,
        ReadOnlySpan<float> yValues,
        int targetPixelWidth,
        Span<float> outX,
        Span<float> outY,
        float bucketSize,
        int totalPoints,
        int targetPoints,
        bool preferAmd)
    {
        if (!GpuPlotContext.TryEnterVulkanExecutionReadLock(preferAmd, out GpuPlotContext.VulkanBackendState? state) || state == null)
            return false;

        try
        {
            if (GpuPlotContext.IsSimulatedExecutionFailure)
                return false;

            GpuBuffer<float>? bInX = null, bInY = null, bOutX = null, bOutY = null;
            try
            {
                bInX = state.BufferPool.Rent(totalPoints);
                bInY = state.BufferPool.Rent(totalPoints);
                bOutX = state.BufferPool.Rent(targetPoints);
                bOutY = state.BufferPool.Rent(targetPoints);

                bInX.CopyFromHost(xValues[..totalPoints], 0);
                bInY.CopyFromHost(yValues[..totalPoints], 0);

                var pc = new GpuPlotContext.VulkanMinMaxPushConstants
                {
                    TotalPoints = totalPoints,
                    TargetPixelWidth = targetPixelWidth,
                    BucketSize = bucketSize
                };
                ReadOnlySpan<byte> pcBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pc, 1));
                uint gridSize = (uint)(((long)targetPixelWidth + 255) / 256);

                lock (state.DispatchLock)
                {
                    Span<VulkanDeviceBuffer> bufs =
                    [
                        (VulkanDeviceBuffer)bInX.UnderlyingResource!,
                        (VulkanDeviceBuffer)bInY.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOutX.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOutY.UnderlyingResource!
                    ];
                    state.Engine.DispatchCompute(state.PipeMinMax, bufs, gridSize, 1, 1, pcBytes);
                    DeviceSync.SynchronizeVulkan(state.Engine);
                }

                bOutX.CopyToHost(outX[..targetPoints], 0);
                bOutY.CopyToHost(outY[..targetPoints], 0);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Vulkan MinMax execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                state.BufferPool.Return(bInX);
                state.BufferPool.Return(bInY);
                state.BufferPool.Return(bOutX);
                state.BufferPool.Return(bOutY);
            }
        }
        finally
        {
            GpuPlotContext.ExitVulkanExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteVulkanTransformCoords(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        Span<float> xOut,
        Span<float> yOut,
        int n,
        float xMin,
        float yMin,
        float pxPerX,
        float pxPerY,
        float dataLeft,
        float dataBottom,
        bool preferAmd)
    {
        if (!GpuPlotContext.TryEnterVulkanExecutionReadLock(preferAmd, out GpuPlotContext.VulkanBackendState? state) || state == null)
            return false;

        try
        {
            if (GpuPlotContext.IsSimulatedExecutionFailure)
                return false;

            GpuBuffer<float>? bInX = null, bInY = null, bOutX = null, bOutY = null;
            try
            {
                bInX = state.BufferPool.Rent(n);
                bInY = state.BufferPool.Rent(n);
                bOutX = state.BufferPool.Rent(n);
                bOutY = state.BufferPool.Rent(n);

                bInX.CopyFromHost(xIn[..n], 0);
                bInY.CopyFromHost(yIn[..n], 0);

                var pc = new GpuPlotContext.VulkanTransformPushConstants
                {
                    N = n,
                    XMin = xMin,
                    YMin = yMin,
                    PxPerX = pxPerX,
                    PxPerY = pxPerY,
                    DataLeft = dataLeft,
                    DataBottom = dataBottom
                };
                ReadOnlySpan<byte> pcBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pc, 1));
                uint itemsPerBlock = 256u * 4u;
                uint gridSize = (uint)(((long)n + itemsPerBlock - 1) / itemsPerBlock);

                lock (state.DispatchLock)
                {
                    Span<VulkanDeviceBuffer> bufs =
                    [
                        (VulkanDeviceBuffer)bInX.UnderlyingResource!,
                        (VulkanDeviceBuffer)bInY.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOutX.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOutY.UnderlyingResource!
                    ];
                    state.Engine.DispatchCompute(state.PipeTransform, bufs, gridSize, 1, 1, pcBytes);
                    DeviceSync.SynchronizeVulkan(state.Engine);
                }

                bOutX.CopyToHost(xOut[..n], 0);
                bOutY.CopyToHost(yOut[..n], 0);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Vulkan TransformCoordinates execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                state.BufferPool.Return(bInX);
                state.BufferPool.Return(bInY);
                state.BufferPool.Return(bOutX);
                state.BufferPool.Return(bOutY);
            }
        }
        finally
        {
            GpuPlotContext.ExitVulkanExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteVulkanBucketAvgs(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        int numBuckets,
        Span<float> avgX,
        Span<float> avgY,
        int totalPoints,
        float bucketSize,
        bool preferAmd)
    {
        if (!GpuPlotContext.TryEnterVulkanExecutionReadLock(preferAmd, out GpuPlotContext.VulkanBackendState? state) || state == null)
            return false;

        try
        {
            if (GpuPlotContext.IsSimulatedExecutionFailure)
                return false;

            GpuBuffer<float>? bInX = null, bInY = null, bOutX = null, bOutY = null;
            try
            {
                bInX = state.BufferPool.Rent(totalPoints);
                bInY = state.BufferPool.Rent(totalPoints);
                bOutX = state.BufferPool.Rent(numBuckets);
                bOutY = state.BufferPool.Rent(numBuckets);

                bInX.CopyFromHost(xIn[..totalPoints], 0);
                bInY.CopyFromHost(yIn[..totalPoints], 0);

                var pc = new GpuPlotContext.VulkanBucketAvgsPushConstants
                {
                    TotalPoints = totalPoints,
                    NumBuckets = numBuckets,
                    BucketSize = bucketSize
                };
                ReadOnlySpan<byte> pcBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pc, 1));
                uint gridSize = (uint)(((long)numBuckets + 255) / 256);

                lock (state.DispatchLock)
                {
                    Span<VulkanDeviceBuffer> bufs =
                    [
                        (VulkanDeviceBuffer)bInX.UnderlyingResource!,
                        (VulkanDeviceBuffer)bInY.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOutX.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOutY.UnderlyingResource!
                    ];
                    state.Engine.DispatchCompute(state.PipeBucketAvgs, bufs, gridSize, 1, 1, pcBytes);
                    DeviceSync.SynchronizeVulkan(state.Engine);
                }

                bOutX.CopyToHost(avgX[..numBuckets], 0);
                bOutY.CopyToHost(avgY[..numBuckets], 0);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Vulkan ComputeBucketAverages execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                state.BufferPool.Return(bInX);
                state.BufferPool.Return(bInY);
                state.BufferPool.Return(bOutX);
                state.BufferPool.Return(bOutY);
            }
        }
        finally
        {
            GpuPlotContext.ExitVulkanExecutionReadLock();
        }
    }

    #endregion

    #region Apple Silicon Metal Compute Dispatch

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteMetalMinMax(
        ReadOnlySpan<float> xValues,
        ReadOnlySpan<float> yValues,
        int targetPixelWidth,
        Span<float> outX,
        Span<float> outY,
        float bucketSize,
        int totalPoints,
        int targetPoints)
    {
        if (!OperatingSystem.IsMacOS() || !GpuPlotContext.TryEnterMetalExecutionReadLock())
            return false;

        try
        {
            return MetalPlotContext.TryExecuteMinMaxMacOS(
                xValues, yValues, targetPixelWidth, outX, outY, bucketSize, totalPoints, targetPoints);
        }
        finally
        {
            GpuPlotContext.ExitMetalExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteMetalTransformCoords(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        Span<float> xOut,
        Span<float> yOut,
        int n,
        float xMin,
        float yMin,
        float pxPerX,
        float pxPerY,
        float dataLeft,
        float dataBottom)
    {
        if (!OperatingSystem.IsMacOS() || !GpuPlotContext.TryEnterMetalExecutionReadLock())
            return false;

        try
        {
            return MetalPlotContext.TryExecuteTransformCoordsMacOS(
                xIn, yIn, xOut, yOut, n, xMin, yMin, pxPerX, pxPerY, dataLeft, dataBottom);
        }
        finally
        {
            GpuPlotContext.ExitMetalExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteMetalBucketAvgs(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        int numBuckets,
        Span<float> avgX,
        Span<float> avgY,
        int totalPoints,
        float bucketSize)
    {
        if (!OperatingSystem.IsMacOS() || !GpuPlotContext.TryEnterMetalExecutionReadLock())
            return false;

        try
        {
            return MetalPlotContext.TryExecuteBucketAvgsMacOS(
                xIn, yIn, numBuckets, avgX, avgY, totalPoints, bucketSize);
        }
        finally
        {
            GpuPlotContext.ExitMetalExecutionReadLock();
        }
    }

    #endregion
}
