// <copyright file="MetalPlotContext.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Threading;
using Glacier.Gpu.Drivers;

namespace Glacier.Plot.Compute;

/// <summary>
/// Bare-metal Apple Silicon Metal compute context, runtime MSL shader compiler, zero-copy
/// <c>MTLResourceStorageModeShared</c> buffer pool, and dispatch manager built strictly on
/// <see cref="MetalDriver.NativeRuntime"/> (<see cref="IMetalRuntime"/>) from published <c>Glacier.Gpu 2.0.0</c>.
/// </summary>
/// <remarks>
/// Every Apple runtime call is strictly isolated behind <c>OperatingSystem.IsMacOS()</c>,
/// <see cref="SupportedOSPlatformAttribute"/>, and <see cref="MethodImplOptions.NoInlining"/>
/// so Windows/Linux hosts never touch <c>libobjc.A.dylib</c> or <c>Metal.framework</c>.
/// </remarks>
internal static unsafe class MetalPlotContext
{
    private const int MaxCachedBuffers = 5;
    private const uint DefaultThreadsPerThreadgroup = 256;

    private static readonly Lock s_initLock = new();
    private static readonly object s_dispatchLock = new();

    private static bool s_initialized;
    private static bool s_available;

    private static IntPtr s_device;
    private static IntPtr s_commandQueue;
    private static IntPtr s_library;

    private static IntPtr s_fnMinMax;
    private static IntPtr s_fnTransformCoords;
    private static IntPtr s_fnBucketAvgs;
    private static IntPtr s_fnKde1D;
    private static IntPtr s_fnKde2D;

    private static IntPtr s_psoMinMax;
    private static IntPtr s_psoTransformCoords;
    private static IntPtr s_psoBucketAvgs;
    private static IntPtr s_psoKde1D;
    private static IntPtr s_psoKde2D;

    private static nuint s_tgMinMax = DefaultThreadsPerThreadgroup;
    private static nuint s_tgTransformCoords = DefaultThreadsPerThreadgroup;
    private static nuint s_tgBucketAvgs = DefaultThreadsPerThreadgroup;
    private static nuint s_tgKde1D = DefaultThreadsPerThreadgroup;
    private static nuint s_tgKde2D = DefaultThreadsPerThreadgroup;

    private static nuint s_threadExecutionWidth;
    private static string s_deviceName = string.Empty;
    private static MTLGPUFamily s_highestFamily = MTLGPUFamily.Unknown;

    // Reusable zero-copy MTLResourceStorageModeShared scratch buffers (guarded by s_dispatchLock).
    private static readonly IntPtr[] s_buffers = new IntPtr[MaxCachedBuffers];
    private static readonly nuint[] s_bufferCapacities = new nuint[MaxCachedBuffers];

    /// <summary>
    /// Metal Shading Language (MSL) ports of all 5 kernels from <c>glacier_plot_kernels.hip</c>.
    /// Note: MSL on Apple Silicon does not support IEEE-754 <c>double</c>;
    /// <c>plot_lttb_bucket_averages_fp32</c> uses Neumaier compensated FP32 summation.
    /// </summary>
    internal const string MslSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct MinMaxParams
        {
            int totalPoints;
            int targetPixelWidth;
            float bucketSize;
        };

        struct TransformParams
        {
            int n;
            float xMin;
            float yMin;
            float pxPerX;
            float pxPerY;
            float dataLeft;
            float dataBottom;
        };

        struct BucketAvgsParams
        {
            int totalPoints;
            int numBuckets;
            float bucketSize;
        };

        struct Kde1DParams
        {
            int numSamples;
            int numGrid;
            float invH2;
            float normFactor;
        };

        struct Kde2DParams
        {
            int numSamples;
            int nx;
            int ny;
            float invHx2;
            float invHy2;
            float normFactor;
        };

        kernel void plot_minmax_decimate_fp32(
            device const float* xIn [[buffer(0)]],
            device const float* yIn [[buffer(1)]],
            device float* outX [[buffer(2)]],
            device float* outY [[buffer(3)]],
            constant MinMaxParams& params [[buffer(4)]],
            uint tgp [[threadgroup_position_in_grid]],
            uint tptg [[threads_per_threadgroup]],
            uint tid [[thread_position_in_threadgroup]])
        {
            int bucket = (int)(tgp * tptg + tid);
            if (bucket >= params.targetPixelWidth) return;

            int start = (int)((float)bucket * params.bucketSize);
            int end = (int)((float)(bucket + 1) * params.bucketSize);
            if (end > params.totalPoints) end = params.totalPoints;
            if (start >= end) return;

            float minVal = yIn[start];
            float maxVal = minVal;
            int minIdx = start;
            int maxIdx = start;

            for (int i = start + 1; i < end; ++i)
            {
                float v = yIn[i];
                if (v < minVal)
                {
                    minVal = v;
                    minIdx = i;
                }
                if (v > maxVal)
                {
                    maxVal = v;
                    maxIdx = i;
                }
            }

            int outIdx = bucket * 2;
            if (minIdx <= maxIdx)
            {
                outX[outIdx] = xIn[minIdx];
                outY[outIdx] = minVal;
                outX[outIdx + 1] = xIn[maxIdx];
                outY[outIdx + 1] = maxVal;
            }
            else
            {
                outX[outIdx] = xIn[maxIdx];
                outY[outIdx] = maxVal;
                outX[outIdx + 1] = xIn[minIdx];
                outY[outIdx + 1] = minVal;
            }
        }

        kernel void plot_transform_coords_fp32(
            device const float* xIn [[buffer(0)]],
            device const float* yIn [[buffer(1)]],
            device float* xOut [[buffer(2)]],
            device float* yOut [[buffer(3)]],
            constant TransformParams& params [[buffer(4)]],
            uint tgp [[threadgroup_position_in_grid]],
            uint tptg [[threads_per_threadgroup]],
            uint tid [[thread_position_in_threadgroup]])
        {
            int baseIdx = (int)((tgp * tptg + tid) * 4u);
            for (int k = 0; k < 4; ++k)
            {
                int idx = baseIdx + k;
                if (idx >= params.n) break;
                xOut[idx] = fma(xIn[idx] - params.xMin, params.pxPerX, params.dataLeft);
                yOut[idx] = params.dataBottom - (yIn[idx] - params.yMin) * params.pxPerY;
            }
        }

        // Base-shifted Neumaier compensated FP32 summation + true division because MSL on Apple Silicon lacks FP64 double.
        kernel void plot_lttb_bucket_averages_fp32(
            device const float* xIn [[buffer(0)]],
            device const float* yIn [[buffer(1)]],
            device float* avgX [[buffer(2)]],
            device float* avgY [[buffer(3)]],
            constant BucketAvgsParams& params [[buffer(4)]],
            uint tgp [[threadgroup_position_in_grid]],
            uint tptg [[threads_per_threadgroup]],
            uint tid [[thread_position_in_threadgroup]])
        {
            int b = (int)(tgp * tptg + tid);
            if (b >= params.numBuckets) return;

            int start = (int)((float)b * params.bucketSize);
            int end = (int)((float)(b + 1) * params.bucketSize);
            if (end > params.totalPoints) end = params.totalPoints;
            int count = end - start;
            if (count <= 0)
            {
                avgX[b] = 0.0f;
                avgY[b] = 0.0f;
                return;
            }

            float baseX = xIn[start];
            float baseY = yIn[start];
            float sumX = 0.0f;
            float compX = 0.0f;
            float sumY = 0.0f;
            float compY = 0.0f;
            for (int i = start; i < end; ++i)
            {
                float vx = xIn[i] - baseX;
                float tx = sumX + vx;
                if (fabs(sumX) >= fabs(vx))
                    compX += (sumX - tx) + vx;
                else
                    compX += (vx - tx) + sumX;
                sumX = tx;

                float vy = yIn[i] - baseY;
                float ty = sumY + vy;
                if (fabs(sumY) >= fabs(vy))
                    compY += (sumY - ty) + vy;
                else
                    compY += (vy - ty) + sumY;
                sumY = ty;
            }

            float fCount = (float)count;
            avgX[b] = baseX + (sumX + compX) / fCount;
            avgY[b] = baseY + (sumY + compY) / fCount;
        }

        kernel void statsviz_kde_evaluate_fp32(
            device const float* samples [[buffer(0)]],
            device const float* grid [[buffer(1)]],
            device float* outDensity [[buffer(2)]],
            constant Kde1DParams& params [[buffer(3)]],
            uint tgp [[threadgroup_position_in_grid]],
            uint tptg [[threads_per_threadgroup]],
            uint tid [[thread_position_in_threadgroup]])
        {
            int g = (int)(tgp * tptg + tid);
            if (g >= params.numGrid) return;

            float gv = grid[g];
            float sum = 0.0f;
            for (int s = 0; s < params.numSamples; ++s)
            {
                float d = gv - samples[s];
                sum += exp(-(d * d) * params.invH2);
            }

            outDensity[g] = sum * params.normFactor;
        }

        kernel void statsviz_kde2d_evaluate_fp32(
            device const float* xSamples [[buffer(0)]],
            device const float* ySamples [[buffer(1)]],
            device const float* xGrid [[buffer(2)]],
            device const float* yGrid [[buffer(3)]],
            device float* outDensity [[buffer(4)]],
            constant Kde2DParams& params [[buffer(5)]],
            uint tgp [[threadgroup_position_in_grid]],
            uint tptg [[threads_per_threadgroup]],
            uint tid [[thread_position_in_threadgroup]])
        {
            int idx = (int)(tgp * tptg + tid);
            int total = params.nx * params.ny;
            if (idx >= total) return;

            int gy = idx / params.nx;
            int gx = idx - gy * params.nx;
            float gridX = xGrid[gx];
            float gridY = yGrid[gy];

            float sum = 0.0f;
            for (int s = 0; s < params.numSamples; ++s)
            {
                float dx = gridX - xSamples[s];
                float dy = gridY - ySamples[s];
                sum += exp(-0.5f * (dx * dx * params.invHx2 + dy * dy * params.invHy2));
            }

            outDensity[idx] = sum * params.normFactor;
        }
        """;

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct MinMaxParams
    {
        public int TotalPoints;
        public int TargetPixelWidth;
        public float BucketSize;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct TransformParams
    {
        public int N;
        public float XMin;
        public float YMin;
        public float PxPerX;
        public float PxPerY;
        public float DataLeft;
        public float DataBottom;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct BucketAvgsParams
    {
        public int TotalPoints;
        public int NumBuckets;
        public float BucketSize;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct Kde1DParams
    {
        public int NumSamples;
        public int NumGrid;
        public float InvH2;
        public float NormFactor;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct Kde2DParams
    {
        public int NumSamples;
        public int Nx;
        public int Ny;
        public float InvHx2;
        public float InvHy2;
        public float NormFactor;
    }

    internal static string DeviceName => s_deviceName;
    internal static nuint ThreadExecutionWidth => s_threadExecutionWidth;
    internal static MTLGPUFamily HighestSupportedFamily => s_highestFamily;

    internal static int AllocatedSharedBufferCount
    {
        get
        {
            lock (s_dispatchLock)
            {
                int count = 0;
                for (int i = 0; i < s_buffers.Length; i++)
                {
                    if (s_buffers[i] != IntPtr.Zero)
                        count++;
                }
                return count;
            }
        }
    }

    internal static bool EnsureInitialized()
    {
        if (!OperatingSystem.IsMacOS())
            return false;

        return EnsureInitializedMacOS();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool EnsureInitializedMacOS()
    {
        if (Volatile.Read(ref s_initialized))
            return Volatile.Read(ref s_available);

        lock (s_initLock)
        {
            if (s_initialized)
                return s_available;

            try
            {
                if (!MetalDriver.IsAvailable())
                {
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                IMetalRuntime rt = MetalDriver.NativeRuntime;
                if (!rt.IsAvailable || rt.GetDeviceCount() <= 0)
                {
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                IntPtr device = rt.CreateDevice(0);
                if (device == IntPtr.Zero)
                {
                    Volatile.Write(ref s_available, false);
                    return false;
                }
                s_device = device;

                MetalDeviceProperties props = rt.GetDeviceProperties(device);
                s_deviceName = props.Name;
                s_highestFamily = props.HighestSupportedFamily;

                IntPtr queue = rt.CreateCommandQueue(device);
                if (queue == IntPtr.Zero)
                {
                    Trace.TraceWarning("Glacier.Plot Metal CreateCommandQueue returned zero.");
                    RollbackInitMacOS(rt);
                    Volatile.Write(ref s_available, false);
                    return false;
                }
                s_commandQueue = queue;

                IntPtr library = rt.CompileLibrary(device, MslSource, out string? compileErr);
                if (library == IntPtr.Zero)
                {
                    Trace.TraceWarning($"Glacier.Plot Metal CompileLibrary failed: {compileErr ?? "(no error message)"}");
                    RollbackInitMacOS(rt);
                    Volatile.Write(ref s_available, false);
                    return false;
                }
                s_library = library;

                if (!CreatePipeline(rt, device, library, "plot_minmax_decimate_fp32", out s_fnMinMax, out s_psoMinMax, out s_tgMinMax) ||
                    !CreatePipeline(rt, device, library, "plot_transform_coords_fp32", out s_fnTransformCoords, out s_psoTransformCoords, out s_tgTransformCoords) ||
                    !CreatePipeline(rt, device, library, "plot_lttb_bucket_averages_fp32", out s_fnBucketAvgs, out s_psoBucketAvgs, out s_tgBucketAvgs) ||
                    !CreatePipeline(rt, device, library, "statsviz_kde_evaluate_fp32", out s_fnKde1D, out s_psoKde1D, out s_tgKde1D) ||
                    !CreatePipeline(rt, device, library, "statsviz_kde2d_evaluate_fp32", out s_fnKde2D, out s_psoKde2D, out s_tgKde2D))
                {
                    RollbackInitMacOS(rt);
                    Volatile.Write(ref s_available, false);
                    return false;
                }

                s_threadExecutionWidth = rt.GetThreadExecutionWidth(s_psoMinMax);
                Volatile.Write(ref s_available, true);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Metal initialization failed: {ex.GetType().Name}: {ex.Message}");
                try
                {
                    RollbackInitMacOS(MetalDriver.NativeRuntime);
                }
                catch (Exception cleanupEx)
                {
                    Trace.TraceWarning($"Glacier.Plot Metal rollback warning: {cleanupEx.GetType().Name}: {cleanupEx.Message}");
                }
                Volatile.Write(ref s_available, false);
            }
            finally
            {
                Volatile.Write(ref s_initialized, true);
            }

            return Volatile.Read(ref s_available);
        }
    }

    internal static bool IsReady => OperatingSystem.IsMacOS() && Volatile.Read(ref s_available) && s_device != IntPtr.Zero;

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool CreatePipeline(
        IMetalRuntime rt,
        IntPtr device,
        IntPtr library,
        string functionName,
        out IntPtr fnHandle,
        out IntPtr psoHandle,
        out nuint threadsPerGroup)
    {
        fnHandle = rt.GetFunction(library, functionName);
        if (fnHandle == IntPtr.Zero)
        {
            Trace.TraceWarning($"Glacier.Plot Metal GetFunction('{functionName}') returned zero.");
            psoHandle = IntPtr.Zero;
            threadsPerGroup = DefaultThreadsPerThreadgroup;
            return false;
        }

        psoHandle = rt.CreateComputePipelineState(device, fnHandle, out string? psoErr);
        if (psoHandle == IntPtr.Zero)
        {
            Trace.TraceWarning($"Glacier.Plot Metal CreateComputePipelineState('{functionName}') failed: {psoErr ?? "(no error message)"}");
            threadsPerGroup = DefaultThreadsPerThreadgroup;
            return false;
        }

        nuint maxThreads = rt.GetMaxTotalThreadsPerThreadgroup(psoHandle);
        nuint execWidth = rt.GetThreadExecutionWidth(psoHandle);
        nuint chosen = Math.Min(maxThreads > 0 ? maxThreads : DefaultThreadsPerThreadgroup, DefaultThreadsPerThreadgroup);
        if (execWidth > 0 && chosen > execWidth)
            chosen = (chosen / execWidth) * execWidth;
        threadsPerGroup = chosen > 0 ? chosen : Math.Max((nuint)1, execWidth);
        return true;
    }

    internal static void ReleaseResources()
    {
        if (!OperatingSystem.IsMacOS())
            return;

        ReleaseResourcesMacOS();
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseResourcesMacOS()
    {
        lock (s_initLock)
        {
            lock (s_dispatchLock)
            {
                try
                {
                    IMetalRuntime rt = MetalDriver.NativeRuntime;
                    ReleaseBuffersMacOS(rt);
                    RollbackInitMacOS(rt);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    Trace.TraceWarning($"Glacier.Plot Metal teardown warning: {ex.GetType().Name}: {ex.Message}");
                }
                finally
                {
                    Volatile.Write(ref s_available, false);
                    Volatile.Write(ref s_initialized, false);
                    s_threadExecutionWidth = 0;
                    s_deviceName = string.Empty;
                    s_highestFamily = MTLGPUFamily.Unknown;
                }
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ReleaseBuffersMacOS(IMetalRuntime rt)
    {
        for (int i = 0; i < s_buffers.Length; i++)
        {
            IntPtr buf = s_buffers[i];
            s_buffers[i] = IntPtr.Zero;
            s_bufferCapacities[i] = 0;
            if (buf != IntPtr.Zero)
                TryRelease(rt, buf, $"Buffer[{i}]");
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void RollbackInitMacOS(IMetalRuntime rt)
    {
        ReleaseAndClear(rt, ref s_psoMinMax, "psoMinMax");
        ReleaseAndClear(rt, ref s_psoTransformCoords, "psoTransformCoords");
        ReleaseAndClear(rt, ref s_psoBucketAvgs, "psoBucketAvgs");
        ReleaseAndClear(rt, ref s_psoKde1D, "psoKde1D");
        ReleaseAndClear(rt, ref s_psoKde2D, "psoKde2D");

        ReleaseAndClear(rt, ref s_fnMinMax, "fnMinMax");
        ReleaseAndClear(rt, ref s_fnTransformCoords, "fnTransformCoords");
        ReleaseAndClear(rt, ref s_fnBucketAvgs, "fnBucketAvgs");
        ReleaseAndClear(rt, ref s_fnKde1D, "fnKde1D");
        ReleaseAndClear(rt, ref s_fnKde2D, "fnKde2D");

        ReleaseAndClear(rt, ref s_library, "library");
        ReleaseAndClear(rt, ref s_commandQueue, "commandQueue");
        ReleaseAndClear(rt, ref s_device, "device");
    }

    [SupportedOSPlatform("macos")]
    private static void ReleaseAndClear(IMetalRuntime rt, ref IntPtr handle, string label)
    {
        IntPtr h = handle;
        handle = IntPtr.Zero;
        if (h != IntPtr.Zero)
            TryRelease(rt, h, label);
    }

    [SupportedOSPlatform("macos")]
    private static void TryRelease(IMetalRuntime rt, IntPtr handle, string label)
    {
        try { rt.ReleaseObject(handle); }
        catch (Exception ex) { Trace.TraceWarning($"Glacier.Plot Metal ReleaseObject({label}) warning: {ex.GetType().Name}: {ex.Message}"); }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static IntPtr EnsureSharedBuffer(IMetalRuntime rt, int slotIndex, nuint requiredBytes)
    {
        // Metal disallows 0-byte allocations; always allocate at least 16 bytes.
        nuint allocBytes = Math.Max(requiredBytes, (nuint)16);
        IntPtr existing = s_buffers[slotIndex];
        if (existing != IntPtr.Zero && s_bufferCapacities[slotIndex] >= allocBytes)
            return existing;

        if (existing != IntPtr.Zero)
        {
            s_buffers[slotIndex] = IntPtr.Zero;
            s_bufferCapacities[slotIndex] = 0;
            TryRelease(rt, existing, $"Buffer[{slotIndex}]");
        }

        // Round up to next 4 KiB page for Apple Silicon UMA buffer reuse.
        nuint alignedBytes = (allocBytes + (nuint)4095) & ~(nuint)4095;
        IntPtr created = rt.CreateSharedBuffer(s_device, alignedBytes);
        if (created == IntPtr.Zero)
            throw new InvalidOperationException($"Metal CreateSharedBuffer({alignedBytes}) returned zero.");

        s_buffers[slotIndex] = created;
        s_bufferCapacities[slotIndex] = alignedBytes;
        return created;
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void CopyToSharedBuffer(IMetalRuntime rt, IntPtr buffer, ReadOnlySpan<float> source)
    {
        if (source.IsEmpty)
            return;

        IntPtr dstPtr = rt.GetBufferContents(buffer);
        if (dstPtr == IntPtr.Zero)
            throw new InvalidOperationException("Metal GetBufferContents returned zero for shared buffer.");

        nuint byteCount = checked((nuint)source.Length * sizeof(float));
        fixed (float* pSrc = source)
        {
            Buffer.MemoryCopy(pSrc, (void*)dstPtr, byteCount, byteCount);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void CopyFromSharedBuffer(IMetalRuntime rt, IntPtr buffer, Span<float> destination)
    {
        if (destination.IsEmpty)
            return;

        IntPtr srcPtr = rt.GetBufferContents(buffer);
        if (srcPtr == IntPtr.Zero)
            throw new InvalidOperationException("Metal GetBufferContents returned zero for shared buffer.");

        nuint byteCount = checked((nuint)destination.Length * sizeof(float));
        fixed (float* pDst = destination)
        {
            Buffer.MemoryCopy((void*)srcPtr, pDst, byteCount, byteCount);
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Dispatch1D(
        IMetalRuntime rt,
        IntPtr pso,
        nuint threadsPerGroup,
        ReadOnlySpan<IntPtr> buffers,
        ReadOnlySpan<byte> uniformBytes,
        nuint uniformBufferIndex,
        int logicalWorkItems)
    {
        nuint groupCount = (nuint)(((long)logicalWorkItems + (long)threadsPerGroup - 1) / (long)threadsPerGroup);
        if (groupCount == 0)
            return;

        IntPtr cmdBuf = IntPtr.Zero;
        IntPtr encoder = IntPtr.Zero;
        try
        {
            cmdBuf = rt.CreateCommandBuffer(s_commandQueue);
            encoder = rt.CreateComputeCommandEncoder(cmdBuf);

            rt.SetComputePipelineState(encoder, pso);
            for (int i = 0; i < buffers.Length; i++)
                rt.SetBuffer(encoder, buffers[i], 0, (nuint)i);

            if (!uniformBytes.IsEmpty)
                rt.SetBytes(encoder, uniformBytes, uniformBufferIndex);

            rt.DispatchThreadgroups(
                encoder,
                MTLSize.Create1D(groupCount),
                MTLSize.Create1D(threadsPerGroup));

            rt.EndEncoding(encoder);
            TryRelease(rt, encoder, "encoder");
            encoder = IntPtr.Zero;

            rt.Commit(cmdBuf);
            rt.WaitUntilCompleted(cmdBuf);
        }
        finally
        {
            if (encoder != IntPtr.Zero)
            {
                try { rt.EndEncoding(encoder); } catch { /* ignore during unwind */ }
                TryRelease(rt, encoder, "encoder");
            }
            if (cmdBuf != IntPtr.Zero)
                TryRelease(rt, cmdBuf, "commandBuffer");
        }
    }

    #region Kernel Dispatchers

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static bool TryExecuteMinMaxMacOS(
        ReadOnlySpan<float> xValues,
        ReadOnlySpan<float> yValues,
        int targetPixelWidth,
        Span<float> outX,
        Span<float> outY,
        float bucketSize,
        int totalPoints,
        int targetPoints)
    {
        if (GpuPlotContext.IsSimulatedExecutionFailure)
            return false;

        lock (s_dispatchLock)
        {
            if (s_psoMinMax == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            try
            {
                IMetalRuntime rt = MetalDriver.NativeRuntime;
                nuint inBytes = checked((nuint)totalPoints * sizeof(float));
                nuint outBytes = checked((nuint)targetPoints * sizeof(float));

                IntPtr bInX = EnsureSharedBuffer(rt, 0, inBytes);
                IntPtr bInY = EnsureSharedBuffer(rt, 1, inBytes);
                IntPtr bOutX = EnsureSharedBuffer(rt, 2, outBytes);
                IntPtr bOutY = EnsureSharedBuffer(rt, 3, outBytes);

                CopyToSharedBuffer(rt, bInX, xValues[..totalPoints]);
                CopyToSharedBuffer(rt, bInY, yValues[..totalPoints]);

                var paramsStruct = new MinMaxParams
                {
                    TotalPoints = totalPoints,
                    TargetPixelWidth = targetPixelWidth,
                    BucketSize = bucketSize
                };
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref paramsStruct, 1));
                ReadOnlySpan<IntPtr> bufs = [bInX, bInY, bOutX, bOutY];

                Dispatch1D(rt, s_psoMinMax, s_tgMinMax, bufs, paramBytes, 4, targetPixelWidth);

                CopyFromSharedBuffer(rt, bOutX, outX[..targetPoints]);
                CopyFromSharedBuffer(rt, bOutY, outY[..targetPoints]);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Metal MinMax execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static bool TryExecuteTransformCoordsMacOS(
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
        if (GpuPlotContext.IsSimulatedExecutionFailure)
            return false;

        lock (s_dispatchLock)
        {
            if (s_psoTransformCoords == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            try
            {
                IMetalRuntime rt = MetalDriver.NativeRuntime;
                nuint bytes = checked((nuint)n * sizeof(float));

                IntPtr bInX = EnsureSharedBuffer(rt, 0, bytes);
                IntPtr bInY = EnsureSharedBuffer(rt, 1, bytes);
                IntPtr bOutX = EnsureSharedBuffer(rt, 2, bytes);
                IntPtr bOutY = EnsureSharedBuffer(rt, 3, bytes);

                CopyToSharedBuffer(rt, bInX, xIn[..n]);
                CopyToSharedBuffer(rt, bInY, yIn[..n]);

                var paramsStruct = new TransformParams
                {
                    N = n,
                    XMin = xMin,
                    YMin = yMin,
                    PxPerX = pxPerX,
                    PxPerY = pxPerY,
                    DataLeft = dataLeft,
                    DataBottom = dataBottom
                };
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref paramsStruct, 1));
                ReadOnlySpan<IntPtr> bufs = [bInX, bInY, bOutX, bOutY];

                int logicalThreads = (n + 3) / 4;
                Dispatch1D(rt, s_psoTransformCoords, s_tgTransformCoords, bufs, paramBytes, 4, logicalThreads);

                CopyFromSharedBuffer(rt, bOutX, xOut[..n]);
                CopyFromSharedBuffer(rt, bOutY, yOut[..n]);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Metal TransformCoordinates execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static bool TryExecuteBucketAvgsMacOS(
        ReadOnlySpan<float> xIn,
        ReadOnlySpan<float> yIn,
        int numBuckets,
        Span<float> avgX,
        Span<float> avgY,
        int totalPoints,
        float bucketSize)
    {
        if (GpuPlotContext.IsSimulatedExecutionFailure)
            return false;

        lock (s_dispatchLock)
        {
            if (s_psoBucketAvgs == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            try
            {
                IMetalRuntime rt = MetalDriver.NativeRuntime;
                nuint inBytes = checked((nuint)totalPoints * sizeof(float));
                nuint outBytes = checked((nuint)numBuckets * sizeof(float));

                IntPtr bInX = EnsureSharedBuffer(rt, 0, inBytes);
                IntPtr bInY = EnsureSharedBuffer(rt, 1, inBytes);
                IntPtr bOutX = EnsureSharedBuffer(rt, 2, outBytes);
                IntPtr bOutY = EnsureSharedBuffer(rt, 3, outBytes);

                CopyToSharedBuffer(rt, bInX, xIn[..totalPoints]);
                CopyToSharedBuffer(rt, bInY, yIn[..totalPoints]);

                var paramsStruct = new BucketAvgsParams
                {
                    TotalPoints = totalPoints,
                    NumBuckets = numBuckets,
                    BucketSize = bucketSize
                };
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref paramsStruct, 1));
                ReadOnlySpan<IntPtr> bufs = [bInX, bInY, bOutX, bOutY];

                Dispatch1D(rt, s_psoBucketAvgs, s_tgBucketAvgs, bufs, paramBytes, 4, numBuckets);

                CopyFromSharedBuffer(rt, bOutX, avgX[..numBuckets]);
                CopyFromSharedBuffer(rt, bOutY, avgY[..numBuckets]);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Metal BucketAverages execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static bool TryExecuteKde1DMacOS(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> grid,
        Span<float> outDensity,
        int numSamples,
        int numGrid,
        float invH2,
        float normFactor)
    {
        if (GpuPlotContext.IsSimulatedExecutionFailure)
            return false;

        lock (s_dispatchLock)
        {
            if (s_psoKde1D == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            try
            {
                IMetalRuntime rt = MetalDriver.NativeRuntime;
                nuint sampleBytes = checked((nuint)numSamples * sizeof(float));
                nuint gridBytes = checked((nuint)numGrid * sizeof(float));

                IntPtr bSamples = EnsureSharedBuffer(rt, 0, sampleBytes);
                IntPtr bGrid = EnsureSharedBuffer(rt, 1, gridBytes);
                IntPtr bOut = EnsureSharedBuffer(rt, 2, gridBytes);

                CopyToSharedBuffer(rt, bSamples, samples[..numSamples]);
                CopyToSharedBuffer(rt, bGrid, grid[..numGrid]);

                var paramsStruct = new Kde1DParams
                {
                    NumSamples = numSamples,
                    NumGrid = numGrid,
                    InvH2 = invH2,
                    NormFactor = normFactor
                };
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref paramsStruct, 1));
                ReadOnlySpan<IntPtr> bufs = [bSamples, bGrid, bOut];

                Dispatch1D(rt, s_psoKde1D, s_tgKde1D, bufs, paramBytes, 3, numGrid);

                CopyFromSharedBuffer(rt, bOut, outDensity[..numGrid]);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Metal Kde1D execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
        }
    }

    [SupportedOSPlatform("macos")]
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static bool TryExecuteKde2DMacOS(
        ReadOnlySpan<float> xSamples,
        ReadOnlySpan<float> ySamples,
        ReadOnlySpan<float> xGrid,
        ReadOnlySpan<float> yGrid,
        Span<float> outDensity,
        int numSamples,
        int nx,
        int ny,
        int gridTotal,
        float invHx2,
        float invHy2,
        float normFactor)
    {
        if (GpuPlotContext.IsSimulatedExecutionFailure)
            return false;

        lock (s_dispatchLock)
        {
            if (s_psoKde2D == IntPtr.Zero || s_commandQueue == IntPtr.Zero)
                return false;

            try
            {
                IMetalRuntime rt = MetalDriver.NativeRuntime;
                nuint sampleBytes = checked((nuint)numSamples * sizeof(float));
                nuint xGridBytes = checked((nuint)nx * sizeof(float));
                nuint yGridBytes = checked((nuint)ny * sizeof(float));
                nuint outBytes = checked((nuint)gridTotal * sizeof(float));

                IntPtr bXS = EnsureSharedBuffer(rt, 0, sampleBytes);
                IntPtr bYS = EnsureSharedBuffer(rt, 1, sampleBytes);
                IntPtr bXG = EnsureSharedBuffer(rt, 2, xGridBytes);
                IntPtr bYG = EnsureSharedBuffer(rt, 3, yGridBytes);
                IntPtr bOut = EnsureSharedBuffer(rt, 4, outBytes);

                CopyToSharedBuffer(rt, bXS, xSamples[..numSamples]);
                CopyToSharedBuffer(rt, bYS, ySamples[..numSamples]);
                CopyToSharedBuffer(rt, bXG, xGrid[..nx]);
                CopyToSharedBuffer(rt, bYG, yGrid[..ny]);

                var paramsStruct = new Kde2DParams
                {
                    NumSamples = numSamples,
                    Nx = nx,
                    Ny = ny,
                    InvHx2 = invHx2,
                    InvHy2 = invHy2,
                    NormFactor = normFactor
                };
                ReadOnlySpan<byte> paramBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref paramsStruct, 1));
                ReadOnlySpan<IntPtr> bufs = [bXS, bYS, bXG, bYG, bOut];

                Dispatch1D(rt, s_psoKde2D, s_tgKde2D, bufs, paramBytes, 5, gridTotal);

                CopyFromSharedBuffer(rt, bOut, outDensity[..gridTotal]);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Metal Kde2D execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
        }
    }

    #endregion
}
