// <copyright file="GpuStatsAccelerator.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Gpu.Common;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Plot.Compute;
using Glacier.Plot.Core;
using Glacier.Plot.Statistical.Kernels;

namespace Glacier.Plot.Statistical.Compute;

/// <summary>
/// Multi-backend GPU hardware accelerator for Glacier.Plot statistical kernels.
/// Accelerates 1D and 2D Kernel Density Estimation (KDE) across NVIDIA CUDA (PTX),
/// AMD ROCm/HIP (COv5 HSACO via <see cref="AmdRdnaEngine"/>), universal Vulkan 1.1–1.3+ compute,
/// and Apple Silicon Metal via <see cref="GpuPlotContext"/>, with multi-threaded AVX-512 / AVX2 / AdvSimd CPU fallback.
/// </summary>
public static unsafe class GpuStatsAccelerator
{
    /// <summary>Gets whether NVIDIA CUDA PTX hardware acceleration is initialized and available.</summary>
    public static bool IsNvidiaAvailable => GpuPlotContext.IsNvidiaAvailable;

    /// <summary>Gets whether AMD ROCm/HIP (or AMD hardware Vulkan) GPU kernel offload is available.</summary>
    public static bool IsAmdAvailable => GpuPlotContext.IsAmdAvailable;

    /// <summary>Gets whether universal hardware Vulkan compute kernel offload is available.</summary>
    public static bool IsVulkanAvailable => GpuPlotContext.IsVulkanAvailable;

    /// <summary>Gets whether Apple Silicon Metal compute kernel offload is available.</summary>
    public static bool IsMetalAvailable => GpuPlotContext.IsMetalAvailable;

    /// <summary>Gets whether bare-metal GPU kernel acceleration is available.</summary>
    public static bool IsGpuAvailable => GpuPlotContext.IsGpuAvailable;

    /// <summary>
    /// Releases all pooled CUDA, AMD HIP, Vulkan, and Apple Metal buffers, streams, pipelines, loaded modules,
    /// and active device contexts.
    /// </summary>
    public static void ReleaseGpuResources() => GpuPlotContext.ReleaseGpuResources();

    #region Kernel Density Estimation (1D)

    public static void EvaluateKde(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> grid,
        float bandwidth,
        Span<float> outDensity,
        GpuTarget target = GpuTarget.Auto)
    {
        GpuPlotContext.ValidateTarget(target);
        if (bandwidth <= 0 || !float.IsFinite(bandwidth))
            throw new ArgumentOutOfRangeException(nameof(bandwidth), "Bandwidth must be finite and positive.");

        int numSamples = samples.Length;
        int numGrid = grid.Length;
        if (numSamples == 0 || numGrid == 0) return;
        if (outDensity.Length < numGrid)
            throw new ArgumentException("Output buffer too small.");

        float invH2 = 1.0f / (2.0f * bandwidth * bandwidth);
        float normFactor = 1.0f / (numSamples * bandwidth * MathF.Sqrt(2.0f * MathF.PI));
        long workItems = (long)numSamples * numGrid;

        switch (target)
        {
            case GpuTarget.Nvidia:
                if (TryExecuteCudaKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor))
                    return;
                if (!IsNvidiaAvailable)
                    throw new PlatformNotSupportedException("NVIDIA CUDA backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("NVIDIA CUDA execution failed for GpuStatsAccelerator.EvaluateKde.");

            case GpuTarget.Amd:
                if (TryExecuteAmdKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor))
                    return;
                if (!IsAmdAvailable)
                    throw new PlatformNotSupportedException("AMD ROCm/HIP backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("AMD GPU execution failed for GpuStatsAccelerator.EvaluateKde.");

            case GpuTarget.Vulkan:
                if (TryExecuteVulkanKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor, preferAmd: false))
                    return;
                if (!IsVulkanAvailable)
                    throw new PlatformNotSupportedException("Hardware Vulkan compute backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Vulkan compute execution failed for GpuStatsAccelerator.EvaluateKde.");

            case GpuTarget.Metal:
                if (TryExecuteMetalKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor))
                    return;
                if (!IsMetalAvailable)
                    throw new PlatformNotSupportedException("Apple Metal backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Apple Metal execution failed for GpuStatsAccelerator.EvaluateKde.");

            case GpuTarget.Auto when workItems >= 32768:
                if (OperatingSystem.IsMacOS() && IsMetalAvailable && TryExecuteMetalKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor))
                    return;
                if (IsNvidiaAvailable && TryExecuteCudaKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor))
                    return;
                if (IsAmdAvailable && TryExecuteAmdKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor))
                    return;
                if (IsVulkanAvailable && TryExecuteVulkanKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor, preferAmd: false))
                    return;
                break;
        }

        KdeKernels.VectorizedKde(samples, grid, bandwidth, outDensity);
    }

    #endregion

    #region Kernel Density Estimation (2D)

    /// <summary>
    /// Evaluates a 2D separable Gaussian Kernel Density Estimate over a Cartesian grid (<paramref name="xGrid"/> x <paramref name="yGrid"/>),
    /// storing results row-major (<c>outDensity[y * xGrid.Length + x]</c>).
    /// Dispatches to CUDA, AMD HIP, or Vulkan compute kernels, or SIMD CPU fallback.
    /// </summary>
    public static void EvaluateKde2D(
        ReadOnlySpan<float> xSamples,
        ReadOnlySpan<float> ySamples,
        ReadOnlySpan<float> xGrid,
        ReadOnlySpan<float> yGrid,
        float bandwidthX,
        float bandwidthY,
        Span<float> outDensity,
        GpuTarget target = GpuTarget.Auto)
    {
        GpuPlotContext.ValidateTarget(target);
        if (xSamples.Length != ySamples.Length)
            throw new ArgumentException("X and Y sample spans must have identical length.");
        if (bandwidthX <= 0 || !float.IsFinite(bandwidthX))
            throw new ArgumentOutOfRangeException(nameof(bandwidthX), "BandwidthX must be finite and positive.");
        if (bandwidthY <= 0 || !float.IsFinite(bandwidthY))
            throw new ArgumentOutOfRangeException(nameof(bandwidthY), "BandwidthY must be finite and positive.");

        int numSamples = xSamples.Length;
        int nx = xGrid.Length;
        int ny = yGrid.Length;
        if (numSamples == 0 || nx == 0 || ny == 0) return;

        int gridTotal = checked(nx * ny);
        if (outDensity.Length < gridTotal)
            throw new ArgumentException("Output buffer too small for nx * ny 2D KDE grid.");

        float invHx2 = 1.0f / (bandwidthX * bandwidthX);
        float invHy2 = 1.0f / (bandwidthY * bandwidthY);
        float normFactor = 1.0f / (numSamples * 2.0f * MathF.PI * bandwidthX * bandwidthY);
        long workItems = (long)numSamples * gridTotal;

        switch (target)
        {
            case GpuTarget.Nvidia:
                if (TryExecuteCudaKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor))
                    return;
                if (!IsNvidiaAvailable)
                    throw new PlatformNotSupportedException("NVIDIA CUDA backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("NVIDIA CUDA execution failed for GpuStatsAccelerator.EvaluateKde2D.");

            case GpuTarget.Amd:
                if (TryExecuteAmdKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor))
                    return;
                if (!IsAmdAvailable)
                    throw new PlatformNotSupportedException("AMD ROCm/HIP backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("AMD GPU execution failed for GpuStatsAccelerator.EvaluateKde2D.");

            case GpuTarget.Vulkan:
                if (TryExecuteVulkanKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor, preferAmd: false))
                    return;
                if (!IsVulkanAvailable)
                    throw new PlatformNotSupportedException("Hardware Vulkan compute backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Vulkan compute execution failed for GpuStatsAccelerator.EvaluateKde2D.");

            case GpuTarget.Metal:
                if (TryExecuteMetalKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor))
                    return;
                if (!IsMetalAvailable)
                    throw new PlatformNotSupportedException("Apple Metal backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                throw new InvalidOperationException("Apple Metal execution failed for GpuStatsAccelerator.EvaluateKde2D.");

            case GpuTarget.Auto when workItems >= 32768:
                if (OperatingSystem.IsMacOS() && IsMetalAvailable && TryExecuteMetalKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor))
                    return;
                if (IsNvidiaAvailable && TryExecuteCudaKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor))
                    return;
                if (IsAmdAvailable && TryExecuteAmdKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor))
                    return;
                if (IsVulkanAvailable && TryExecuteVulkanKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor, preferAmd: false))
                    return;
                break;
        }

        KdeKernels.VectorizedKde2D(xSamples, ySamples, xGrid, yGrid, bandwidthX, bandwidthY, outDensity);
    }

    #endregion

    #region NVIDIA CUDA Dispatch

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteCudaKde1D(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> grid,
        Span<float> outDensity,
        int numSamples,
        int numGrid,
        float invH2,
        float normFactor)
    {
        if (!GpuPlotContext.TryEnterNvidiaExecutionReadLock())
            return false;

        try
        {
            if (GpuPlotContext.Kde1DFn == IntPtr.Zero)
                return false;
            if (!GpuPlotContext.CheckCuda(CuDriver.CtxSetCurrent(GpuPlotContext.ContextHandle), "CtxSetCurrent"))
                return false;

            var slot = GpuPlotContext.RentCudaSlot();
            if (slot == null)
                return false;

            bool poison = false;
            try
            {
                if (!slot.EnsureBuffers(numSamples, numGrid, numGrid, 0))
                {
                    poison = true;
                    return false;
                }

                slot.B0!.CopyFromHost(samples[..numSamples], 0, slot.Stream);
                slot.B1!.CopyFromHost(grid[..numGrid], 0, slot.Stream);

                IntPtr dSamples = slot.B0.DevicePointer;
                IntPtr dGrid = slot.B1.DevicePointer;
                IntPtr dOut = slot.B2!.DevicePointer;

                void** pArgs = stackalloc void*[7];
                pArgs[0] = &dSamples;
                pArgs[1] = &dGrid;
                pArgs[2] = &dOut;
                pArgs[3] = &numSamples;
                pArgs[4] = &numGrid;
                pArgs[5] = &invH2;
                pArgs[6] = &normFactor;

                uint blockSize = 256;
                uint gridSize = (uint)(((long)numGrid + blockSize - 1) / blockSize);

                if (!GpuPlotContext.CheckCuda(
                    CuDriver.LaunchKernel(
                        GpuPlotContext.Kde1DFn,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        0, slot.Stream,
                        (IntPtr)pArgs,
                        IntPtr.Zero),
                    "LaunchKernel(statsviz_kde_evaluate_fp32)"))
                {
                    poison = true;
                    return false;
                }

                slot.B2.CopyToHost(outDensity[..numGrid], 0, slot.Stream);
                DeviceSync.SynchronizeCuda(slot.Stream);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                poison = true;
                Trace.TraceWarning($"Glacier.Plot CUDA Kde1D execution failed: {ex.GetType().Name}: {ex.Message}");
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
    private static bool TryExecuteCudaKde2D(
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
        if (!GpuPlotContext.TryEnterNvidiaExecutionReadLock())
            return false;

        try
        {
            if (GpuPlotContext.Kde2DFn == IntPtr.Zero)
                return false;
            if (!GpuPlotContext.CheckCuda(CuDriver.CtxSetCurrent(GpuPlotContext.ContextHandle), "CtxSetCurrent"))
                return false;

            var slot = GpuPlotContext.RentCudaSlot();
            if (slot == null)
                return false;

            bool poison = false;
            try
            {
                if (!slot.EnsureBuffers(numSamples, numSamples, nx, ny, gridTotal))
                {
                    poison = true;
                    return false;
                }

                slot.B0!.CopyFromHost(xSamples[..numSamples], 0, slot.Stream);
                slot.B1!.CopyFromHost(ySamples[..numSamples], 0, slot.Stream);
                slot.B2!.CopyFromHost(xGrid[..nx], 0, slot.Stream);
                slot.B3!.CopyFromHost(yGrid[..ny], 0, slot.Stream);

                IntPtr dXSamples = slot.B0.DevicePointer;
                IntPtr dYSamples = slot.B1.DevicePointer;
                IntPtr dXGrid = slot.B2.DevicePointer;
                IntPtr dYGrid = slot.B3.DevicePointer;
                IntPtr dOut = slot.B4!.DevicePointer;

                void** pArgs = stackalloc void*[11];
                pArgs[0] = &dXSamples;
                pArgs[1] = &dYSamples;
                pArgs[2] = &dXGrid;
                pArgs[3] = &dYGrid;
                pArgs[4] = &dOut;
                pArgs[5] = &numSamples;
                pArgs[6] = &nx;
                pArgs[7] = &ny;
                pArgs[8] = &invHx2;
                pArgs[9] = &invHy2;
                pArgs[10] = &normFactor;

                uint blockSize = 256;
                uint gridSize = (uint)(((long)gridTotal + blockSize - 1) / blockSize);

                if (!GpuPlotContext.CheckCuda(
                    CuDriver.LaunchKernel(
                        GpuPlotContext.Kde2DFn,
                        gridSize, 1, 1,
                        blockSize, 1, 1,
                        0, slot.Stream,
                        (IntPtr)pArgs,
                        IntPtr.Zero),
                    "LaunchKernel(statsviz_kde2d_evaluate_fp32)"))
                {
                    poison = true;
                    return false;
                }

                slot.B4.CopyToHost(outDensity[..gridTotal], 0, slot.Stream);
                DeviceSync.SynchronizeCuda(slot.Stream);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                poison = true;
                Trace.TraceWarning($"Glacier.Plot CUDA Kde2D execution failed: {ex.GetType().Name}: {ex.Message}");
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
    private static bool TryExecuteAmdKde1D(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> grid,
        Span<float> outDensity,
        int numSamples,
        int numGrid,
        float invH2,
        float normFactor)
    {
        if (GpuPlotContext.TryEnterHipExecutionReadLock(out AmdRdnaEngine? engine, out GpuBufferPool<float>? pool))
        {
            try
            {
                if (engine == null || pool == null || GpuPlotContext.HipKde1DFn == IntPtr.Zero)
                    return false;

                var slot = GpuPlotContext.RentHipSlot();
                if (slot == null)
                    return false;

                bool poison = false;
                GpuBuffer<float>? bSamples = null, bGrid = null, bOut = null;
                try
                {
                    bSamples = pool.Rent(numSamples);
                    bGrid = pool.Rent(numGrid);
                    bOut = pool.Rent(numGrid);

                    bSamples.CopyFromHost(samples[..numSamples], 0, slot.Stream);
                    bGrid.CopyFromHost(grid[..numGrid], 0, slot.Stream);

                    IntPtr dSamples = bSamples.DevicePointer;
                    IntPtr dGrid = bGrid.DevicePointer;
                    IntPtr dOut = bOut.DevicePointer;

                    Span<IntPtr> kParams = stackalloc IntPtr[7];
                    kParams[0] = (IntPtr)(&dSamples);
                    kParams[1] = (IntPtr)(&dGrid);
                    kParams[2] = (IntPtr)(&dOut);
                    kParams[3] = (IntPtr)(&numSamples);
                    kParams[4] = (IntPtr)(&numGrid);
                    kParams[5] = (IntPtr)(&invH2);
                    kParams[6] = (IntPtr)(&normFactor);

                    uint blockSize = 256;
                    uint gridSize = (uint)(((long)numGrid + blockSize - 1) / blockSize);
                    engine.LaunchKernel(GpuPlotContext.HipKde1DFn, gridSize, 1, 1, blockSize, 1, 1, 0, slot.Stream, kParams);

                    bOut.CopyToHost(outDensity[..numGrid], 0, slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, engine.DeviceOrdinal);
                    return true;
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    poison = true;
                    Trace.TraceWarning($"Glacier.Plot HIP Kde1D execution failed: {ex.GetType().Name}: {ex.Message}");
                    return false;
                }
                finally
                {
                    pool.Return(bSamples);
                    pool.Return(bGrid);
                    pool.Return(bOut);
                    GpuPlotContext.ReturnHipSlot(slot, poison);
                }
            }
            finally
            {
                GpuPlotContext.ExitHipExecutionReadLock();
            }
        }

        return TryExecuteVulkanKde1D(samples, grid, outDensity, numSamples, numGrid, invH2, normFactor, preferAmd: true);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteAmdKde2D(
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
        if (GpuPlotContext.TryEnterHipExecutionReadLock(out AmdRdnaEngine? engine, out GpuBufferPool<float>? pool))
        {
            try
            {
                if (engine == null || pool == null || GpuPlotContext.HipKde2DFn == IntPtr.Zero)
                    return false;

                var slot = GpuPlotContext.RentHipSlot();
                if (slot == null)
                    return false;

                bool poison = false;
                GpuBuffer<float>? bXS = null, bYS = null, bXG = null, bYG = null, bOut = null;
                try
                {
                    bXS = pool.Rent(numSamples);
                    bYS = pool.Rent(numSamples);
                    bXG = pool.Rent(nx);
                    bYG = pool.Rent(ny);
                    bOut = pool.Rent(gridTotal);

                    bXS.CopyFromHost(xSamples[..numSamples], 0, slot.Stream);
                    bYS.CopyFromHost(ySamples[..numSamples], 0, slot.Stream);
                    bXG.CopyFromHost(xGrid[..nx], 0, slot.Stream);
                    bYG.CopyFromHost(yGrid[..ny], 0, slot.Stream);

                    IntPtr dXS = bXS.DevicePointer;
                    IntPtr dYS = bYS.DevicePointer;
                    IntPtr dXG = bXG.DevicePointer;
                    IntPtr dYG = bYG.DevicePointer;
                    IntPtr dOut = bOut.DevicePointer;

                    Span<IntPtr> kParams = stackalloc IntPtr[11];
                    kParams[0] = (IntPtr)(&dXS);
                    kParams[1] = (IntPtr)(&dYS);
                    kParams[2] = (IntPtr)(&dXG);
                    kParams[3] = (IntPtr)(&dYG);
                    kParams[4] = (IntPtr)(&dOut);
                    kParams[5] = (IntPtr)(&numSamples);
                    kParams[6] = (IntPtr)(&nx);
                    kParams[7] = (IntPtr)(&ny);
                    kParams[8] = (IntPtr)(&invHx2);
                    kParams[9] = (IntPtr)(&invHy2);
                    kParams[10] = (IntPtr)(&normFactor);

                    uint blockSize = 256;
                    uint gridSize = (uint)(((long)gridTotal + blockSize - 1) / blockSize);
                    engine.LaunchKernel(GpuPlotContext.HipKde2DFn, gridSize, 1, 1, blockSize, 1, 1, 0, slot.Stream, kParams);

                    bOut.CopyToHost(outDensity[..gridTotal], 0, slot.Stream);
                    DeviceSync.SynchronizeHip(slot.Stream, engine.DeviceOrdinal);
                    return true;
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    poison = true;
                    Trace.TraceWarning($"Glacier.Plot HIP Kde2D execution failed: {ex.GetType().Name}: {ex.Message}");
                    return false;
                }
                finally
                {
                    pool.Return(bXS);
                    pool.Return(bYS);
                    pool.Return(bXG);
                    pool.Return(bYG);
                    pool.Return(bOut);
                    GpuPlotContext.ReturnHipSlot(slot, poison);
                }
            }
            finally
            {
                GpuPlotContext.ExitHipExecutionReadLock();
            }
        }

        return TryExecuteVulkanKde2D(xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor, preferAmd: true);
    }

    #endregion

    #region Universal Vulkan 1.1-1.3+ Compute Dispatch

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteVulkanKde1D(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> grid,
        Span<float> outDensity,
        int numSamples,
        int numGrid,
        float invH2,
        float normFactor,
        bool preferAmd)
    {
        if (!GpuPlotContext.TryEnterVulkanExecutionReadLock(preferAmd, out GpuPlotContext.VulkanBackendState? state) || state == null)
            return false;

        try
        {
            if (GpuPlotContext.IsSimulatedExecutionFailure)
                return false;

            GpuBuffer<float>? bSamples = null, bGrid = null, bOut = null;
            try
            {
                bSamples = state.BufferPool.Rent(numSamples);
                bGrid = state.BufferPool.Rent(numGrid);
                bOut = state.BufferPool.Rent(numGrid);

                bSamples.CopyFromHost(samples[..numSamples], 0);
                bGrid.CopyFromHost(grid[..numGrid], 0);

                var pc = new GpuPlotContext.VulkanKde1DPushConstants
                {
                    NumSamples = numSamples,
                    NumGrid = numGrid,
                    InvH2 = invH2,
                    NormFactor = normFactor
                };
                ReadOnlySpan<byte> pcBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pc, 1));
                uint gridSize = (uint)(((long)numGrid + 255) / 256);

                lock (state.DispatchLock)
                {
                    Span<VulkanDeviceBuffer> bufs =
                    [
                        (VulkanDeviceBuffer)bSamples.UnderlyingResource!,
                        (VulkanDeviceBuffer)bGrid.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOut.UnderlyingResource!
                    ];
                    state.Engine.DispatchCompute(state.PipeKde1D, bufs, gridSize, 1, 1, pcBytes);
                    DeviceSync.SynchronizeVulkan(state.Engine);
                }

                bOut.CopyToHost(outDensity[..numGrid], 0);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Vulkan Kde1D execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                state.BufferPool.Return(bSamples);
                state.BufferPool.Return(bGrid);
                state.BufferPool.Return(bOut);
            }
        }
        finally
        {
            GpuPlotContext.ExitVulkanExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteVulkanKde2D(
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
        float normFactor,
        bool preferAmd)
    {
        if (!GpuPlotContext.TryEnterVulkanExecutionReadLock(preferAmd, out GpuPlotContext.VulkanBackendState? state) || state == null)
            return false;

        try
        {
            if (GpuPlotContext.IsSimulatedExecutionFailure)
                return false;

            GpuBuffer<float>? bXS = null, bYS = null, bXG = null, bYG = null, bOut = null;
            try
            {
                bXS = state.BufferPool.Rent(numSamples);
                bYS = state.BufferPool.Rent(numSamples);
                bXG = state.BufferPool.Rent(nx);
                bYG = state.BufferPool.Rent(ny);
                bOut = state.BufferPool.Rent(gridTotal);

                bXS.CopyFromHost(xSamples[..numSamples], 0);
                bYS.CopyFromHost(ySamples[..numSamples], 0);
                bXG.CopyFromHost(xGrid[..nx], 0);
                bYG.CopyFromHost(yGrid[..ny], 0);

                var pc = new GpuPlotContext.VulkanKde2DPushConstants
                {
                    NumSamples = numSamples,
                    Nx = nx,
                    Ny = ny,
                    InvHx2 = invHx2,
                    InvHy2 = invHy2,
                    NormFactor = normFactor
                };
                ReadOnlySpan<byte> pcBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref pc, 1));
                uint gridSize = (uint)(((long)gridTotal + 255) / 256);

                lock (state.DispatchLock)
                {
                    Span<VulkanDeviceBuffer> bufs =
                    [
                        (VulkanDeviceBuffer)bXS.UnderlyingResource!,
                        (VulkanDeviceBuffer)bYS.UnderlyingResource!,
                        (VulkanDeviceBuffer)bXG.UnderlyingResource!,
                        (VulkanDeviceBuffer)bYG.UnderlyingResource!,
                        (VulkanDeviceBuffer)bOut.UnderlyingResource!
                    ];
                    state.Engine.DispatchCompute(state.PipeKde2D, bufs, gridSize, 1, 1, pcBytes);
                    DeviceSync.SynchronizeVulkan(state.Engine);
                }

                bOut.CopyToHost(outDensity[..gridTotal], 0);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Vulkan Kde2D execution failed: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
            finally
            {
                state.BufferPool.Return(bXS);
                state.BufferPool.Return(bYS);
                state.BufferPool.Return(bXG);
                state.BufferPool.Return(bYG);
                state.BufferPool.Return(bOut);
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
    private static bool TryExecuteMetalKde1D(
        ReadOnlySpan<float> samples,
        ReadOnlySpan<float> grid,
        Span<float> outDensity,
        int numSamples,
        int numGrid,
        float invH2,
        float normFactor)
    {
        if (!OperatingSystem.IsMacOS() || !GpuPlotContext.TryEnterMetalExecutionReadLock())
            return false;

        try
        {
            return MetalPlotContext.TryExecuteKde1DMacOS(
                samples, grid, outDensity, numSamples, numGrid, invH2, normFactor);
        }
        finally
        {
            GpuPlotContext.ExitMetalExecutionReadLock();
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool TryExecuteMetalKde2D(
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
        if (!OperatingSystem.IsMacOS() || !GpuPlotContext.TryEnterMetalExecutionReadLock())
            return false;

        try
        {
            return MetalPlotContext.TryExecuteKde2DMacOS(
                xSamples, ySamples, xGrid, yGrid, outDensity, numSamples, nx, ny, gridTotal, invHx2, invHy2, normFactor);
        }
        finally
        {
            GpuPlotContext.ExitMetalExecutionReadLock();
        }
    }

    #endregion
}
