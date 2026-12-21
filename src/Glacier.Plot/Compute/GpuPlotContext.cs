// <copyright file="GpuPlotContext.cs" company="Glacier High-Performance Ecosystem">
// Copyright (c) 2026 Ian Cowley. All rights reserved.
// Licensed under the MIT License.
// </copyright>

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using Glacier.Gpu.Common;
using Glacier.Gpu.Compilation;
using Glacier.Gpu.Drivers;
using Glacier.Gpu.Engines;
using Glacier.Plot.Core;
using Glacier.Plot.Statistical.Compute;

namespace Glacier.Plot.Compute;

/// <summary>
/// Unified multi-backend GPU context, compiled kernel manager, and <see cref="GpuBufferPool{T}"/> /
/// <see cref="PinnedHostBuffer{T}"/> resource pool across NVIDIA CUDA, AMD ROCm/HIP (COv5 HSACO),
/// universal Vulkan 1.1–1.3+ compute, and Apple Silicon Metal via <c>Glacier.Gpu 2.0.0</c>.
/// </summary>
internal static unsafe class GpuPlotContext
{
    private const int MaxPooledSlots = 8;
    private const nuint MaxIdleSlotBytes = (nuint)(256UL * 1024UL * 1024UL);
    private const nuint MaxTotalIdlePoolBytes = (nuint)(512UL * 1024UL * 1024UL);
    private const string EmbeddedHipHsacoSuffix = "glacier_plot_kernels.hsaco";

    private static readonly Lock s_nvInitLock = new();
    private static readonly Lock s_amdInitLock = new();
    private static readonly Lock s_vkInitLock = new();
    private static readonly object s_cudaPoolLock = new();
    private static readonly object s_hipPoolLock = new();
    private static readonly object s_vkDispatchLock = new();
    private static readonly ReaderWriterLockSlim s_lifecycleLock = new(LockRecursionPolicy.NoRecursion);

    // NVIDIA CUDA state
    private static bool s_nvidiaInitialized;
    private static bool s_nvidiaAvailable;
    private static IntPtr s_cuContext;
    private static IntPtr s_plotModule;
    private static IntPtr s_statsModule;
    private static IntPtr s_fnMinMax;
    private static IntPtr s_fnTransformCoords;
    private static IntPtr s_fnBucketAvgs;
    private static IntPtr s_fnKde1D;
    private static IntPtr s_fnKde2D;
    private static readonly Stack<CudaStreamSlot> s_freeCudaSlots = new();
    private static int s_inUseCudaSlots;
    private static nuint s_pooledIdleCudaBytes;

    // AMD ROCm/HIP state
    private static bool s_hipInitialized;
    private static bool s_hipAvailable;
    private static AmdRdnaEngine? s_amdEngine;
    private static GpuBufferPool<float>? s_hipBufferPool;
    private static IntPtr s_hipModule;
    private static IntPtr s_hipFnMinMax;
    private static IntPtr s_hipFnTransformCoords;
    private static IntPtr s_hipFnBucketAvgs;
    private static IntPtr s_hipFnKde1D;
    private static IntPtr s_hipFnKde2D;
    private static readonly Stack<HipStreamSlot> s_freeHipSlots = new();
    private static int s_inUseHipSlots;

    // Vulkan Compute state
    private static bool s_vkInitialized;
    private static bool s_vkAvailable;
    private static VulkanBackendState? s_vkPrimary;
    private static VulkanBackendState? s_vkAmd;

    // Deterministic test scopes
    private static readonly AsyncLocal<bool> s_simulateNvidiaUnavailable = new();
    private static readonly AsyncLocal<bool> s_simulateAmdUnavailable = new();
    private static readonly AsyncLocal<bool> s_simulateVulkanUnavailable = new();
    private static readonly AsyncLocal<bool> s_simulateMetalUnavailable = new();
    private static readonly AsyncLocal<bool> s_simulateExecutionFailure = new();

    static GpuPlotContext()
    {
        AppDomain.CurrentDomain.ProcessExit += static (_, _) =>
        {
            try
            {
                ReleaseGpuResources();
            }
            catch (Exception ex)
            {
                Trace.TraceWarning($"Glacier.Plot ProcessExit GPU cleanup warning: {ex.GetType().Name}: {ex.Message}");
            }
        };
    }

    internal static bool IsNvidiaAvailable
    {
        get
        {
            if (s_simulateNvidiaUnavailable.Value)
                return false;

            s_lifecycleLock.EnterReadLock();
            try
            {
                return !s_simulateNvidiaUnavailable.Value && EnsureNvidiaInitialized();
            }
            finally
            {
                s_lifecycleLock.ExitReadLock();
            }
        }
    }

    internal static bool IsAmdAvailable
    {
        get
        {
            if (s_simulateAmdUnavailable.Value)
                return false;

            s_lifecycleLock.EnterReadLock();
            try
            {
                if (s_simulateAmdUnavailable.Value)
                    return false;

                if (EnsureHipInitialized())
                    return true;

                if (!s_simulateVulkanUnavailable.Value && EnsureVulkanInitialized())
                    return s_vkAmd != null;

                return false;
            }
            finally
            {
                s_lifecycleLock.ExitReadLock();
            }
        }
    }

    internal static bool IsVulkanAvailable
    {
        get
        {
            if (s_simulateVulkanUnavailable.Value)
                return false;

            s_lifecycleLock.EnterReadLock();
            try
            {
                return !s_simulateVulkanUnavailable.Value && EnsureVulkanInitialized();
            }
            finally
            {
                s_lifecycleLock.ExitReadLock();
            }
        }
    }

    internal static bool IsMetalAvailable
    {
        get
        {
            if (!OperatingSystem.IsMacOS() || s_simulateMetalUnavailable.Value)
                return false;

            s_lifecycleLock.EnterReadLock();
            try
            {
                return !s_simulateMetalUnavailable.Value && MetalPlotContext.EnsureInitialized();
            }
            finally
            {
                s_lifecycleLock.ExitReadLock();
            }
        }
    }

    internal static bool IsGpuAvailable => IsNvidiaAvailable || IsAmdAvailable || IsVulkanAvailable || IsMetalAvailable;

    internal static IntPtr ContextHandle => s_cuContext;
    internal static IntPtr MinMaxFn => s_fnMinMax;
    internal static IntPtr TransformCoordsFn => s_fnTransformCoords;
    internal static IntPtr BucketAvgsFn => s_fnBucketAvgs;
    internal static IntPtr Kde1DFn => s_fnKde1D;
    internal static IntPtr Kde2DFn => s_fnKde2D;

    internal static int PooledSlotCount
    {
        get
        {
            lock (s_cudaPoolLock) return s_freeCudaSlots.Count;
        }
    }

    internal static int HipPooledSlotCount
    {
        get
        {
            lock (s_hipPoolLock) return s_freeHipSlots.Count;
        }
    }

    internal static int VulkanPooledBufferCount
        => s_vkPrimary?.BufferPool.PooledCount ?? 0;

    internal static void ValidateTarget(GpuTarget target)
    {
        switch (target)
        {
            case GpuTarget.Auto:
            case GpuTarget.Cpu:
                return;
            case GpuTarget.Nvidia:
                if (!IsNvidiaAvailable)
                {
                    throw new PlatformNotSupportedException(
                        "NVIDIA CUDA backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                }
                return;
            case GpuTarget.Amd:
                if (!IsAmdAvailable)
                {
                    throw new PlatformNotSupportedException(
                        "AMD ROCm/HIP (and AMD Vulkan) backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                }
                return;
            case GpuTarget.Vulkan:
                if (!IsVulkanAvailable)
                {
                    throw new PlatformNotSupportedException(
                        "Hardware Vulkan compute backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                }
                return;
            case GpuTarget.Metal:
                if (!IsMetalAvailable)
                {
                    throw new PlatformNotSupportedException(
                        "Apple Metal backend is not available on this host; use GpuTarget.Auto or GpuTarget.Cpu.");
                }
                return;
            default:
                throw new ArgumentOutOfRangeException(nameof(target), target, "Unsupported GpuTarget value.");
        }
    }

    internal static nuint ComputeFloatBufferBytes(int elementCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(elementCount);
        return checked((nuint)elementCount * (nuint)sizeof(float));
    }

    internal static bool CheckCuda(int status, string operation)
    {
        if (status == 0) return true;
        Trace.TraceWarning($"Glacier.Plot CUDA '{operation}' failed with status code {status}.");
        return false;
    }

    #region Execution Read Locks

    internal static bool TryEnterNvidiaExecutionReadLock()
    {
        if (s_simulateNvidiaUnavailable.Value)
            return false;

        s_lifecycleLock.EnterReadLock();
        bool transferLockToCaller = false;
        try
        {
            if (!s_simulateNvidiaUnavailable.Value &&
                EnsureNvidiaInitialized() &&
                Volatile.Read(ref s_nvidiaAvailable) &&
                s_cuContext != IntPtr.Zero)
            {
                transferLockToCaller = true;
                return true;
            }
            return false;
        }
        finally
        {
            if (!transferLockToCaller)
                s_lifecycleLock.ExitReadLock();
        }
    }

    internal static void ExitNvidiaExecutionReadLock() => s_lifecycleLock.ExitReadLock();

    internal static bool TryEnterHipExecutionReadLock(out AmdRdnaEngine? engine, out GpuBufferPool<float>? pool)
    {
        engine = null;
        pool = null;
        if (s_simulateAmdUnavailable.Value)
            return false;

        s_lifecycleLock.EnterReadLock();
        bool transferLockToCaller = false;
        try
        {
            if (!s_simulateAmdUnavailable.Value &&
                EnsureHipInitialized() &&
                Volatile.Read(ref s_hipAvailable) &&
                s_amdEngine is { IsInitialized: true } &&
                s_hipBufferPool is { IsDisposed: false })
            {
                engine = s_amdEngine;
                pool = s_hipBufferPool;
                transferLockToCaller = true;
                return true;
            }
            return false;
        }
        finally
        {
            if (!transferLockToCaller)
                s_lifecycleLock.ExitReadLock();
        }
    }

    internal static void ExitHipExecutionReadLock() => s_lifecycleLock.ExitReadLock();

    internal static bool TryEnterVulkanExecutionReadLock(bool preferAmd, out VulkanBackendState? state)
    {
        state = null;
        if (preferAmd && s_simulateAmdUnavailable.Value)
            return false;
        if (s_simulateVulkanUnavailable.Value)
            return false;

        s_lifecycleLock.EnterReadLock();
        bool transferLockToCaller = false;
        try
        {
            if ((!preferAmd || !s_simulateAmdUnavailable.Value) &&
                !s_simulateVulkanUnavailable.Value &&
                EnsureVulkanInitialized() &&
                Volatile.Read(ref s_vkAvailable))
            {
                state = preferAmd ? s_vkAmd : s_vkPrimary;
                if (state is { Engine.IsInitialized: true, BufferPool.IsDisposed: false })
                {
                    transferLockToCaller = true;
                    return true;
                }
            }
            return false;
        }
        finally
        {
            if (!transferLockToCaller)
                s_lifecycleLock.ExitReadLock();
        }
    }

    internal static void ExitVulkanExecutionReadLock() => s_lifecycleLock.ExitReadLock();

    internal static bool TryEnterMetalExecutionReadLock()
    {
        if (!OperatingSystem.IsMacOS() || s_simulateMetalUnavailable.Value)
            return false;

        s_lifecycleLock.EnterReadLock();
        bool transferLockToCaller = false;
        try
        {
            if (!s_simulateMetalUnavailable.Value &&
                MetalPlotContext.EnsureInitialized() &&
                MetalPlotContext.IsReady)
            {
                transferLockToCaller = true;
                return true;
            }
            return false;
        }
        finally
        {
            if (!transferLockToCaller)
                s_lifecycleLock.ExitReadLock();
        }
    }

    internal static void ExitMetalExecutionReadLock() => s_lifecycleLock.ExitReadLock();

    #endregion

    #region CUDA Slot Pool (Glacier.Gpu GpuBuffer<float> + PinnedHostBuffer<float>)

    internal sealed class CudaStreamSlot : IDisposable
    {
        public IntPtr Stream;
        public GpuBuffer<float>? B0;
        public GpuBuffer<float>? B1;
        public GpuBuffer<float>? B2;
        public GpuBuffer<float>? B3;
        public GpuBuffer<float>? B4;
        public PinnedHostBuffer<float>? H0;
        public PinnedHostBuffer<float>? H1;
        public PinnedHostBuffer<float>? H2;
        public PinnedHostBuffer<float>? H3;
        public PinnedHostBuffer<float>? H4;
        private bool _disposed;

        public nuint TotalAllocatedBytes =>
            (B0?.SizeInBytes ?? 0) + (B1?.SizeInBytes ?? 0) + (B2?.SizeInBytes ?? 0) +
            (B3?.SizeInBytes ?? 0) + (B4?.SizeInBytes ?? 0);

        public CudaStreamSlot(IntPtr stream)
        {
            Stream = stream;
        }

        public bool EnsureBuffers(int elem0, int elem1, int elem2, int elem3, int elem4 = 0, bool usePinnedHost = false)
        {
            return EnsureDeviceBuffer(ref B0, elem0)
                && EnsureDeviceBuffer(ref B1, elem1)
                && EnsureDeviceBuffer(ref B2, elem2)
                && EnsureDeviceBuffer(ref B3, elem3)
                && EnsureDeviceBuffer(ref B4, elem4)
                && (!usePinnedHost || (
                    EnsurePinnedHost(ref H0, elem0) &&
                    EnsurePinnedHost(ref H1, elem1) &&
                    EnsurePinnedHost(ref H2, elem2) &&
                    EnsurePinnedHost(ref H3, elem3) &&
                    EnsurePinnedHost(ref H4, elem4)));
        }

        private static bool EnsureDeviceBuffer(ref GpuBuffer<float>? buf, int requiredElements)
        {
            if (requiredElements <= 0)
                return true;
            if (buf is { IsDisposed: false } && buf.ElementCount >= requiredElements)
                return true;

            if (buf != null)
            {
                var old = buf;
                buf = null;
                try { old.Dispose(); }
                catch (Exception ex) { Trace.TraceWarning($"Glacier.Plot CUDA buffer dispose warning: {ex.Message}"); }
            }

            try
            {
                buf = GpuBuffer<float>.AllocateCuda(requiredElements);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot CUDA GpuBuffer.AllocateCuda({requiredElements}) failed: {ex.Message}");
                return false;
            }
            catch (OutOfMemoryException)
            {
                DrainIdleCudaSlots();
                try
                {
                    buf = GpuBuffer<float>.AllocateCuda(requiredElements);
                    return true;
                }
                catch (Exception ex)
                {
                    Trace.TraceWarning($"Glacier.Plot CUDA GpuBuffer.AllocateCuda retry({requiredElements}) failed: {ex.Message}");
                    return false;
                }
            }
        }

        private static bool EnsurePinnedHost(ref PinnedHostBuffer<float>? host, int requiredElements)
        {
            if (requiredElements <= 0)
                return true;
            if (host is { IsDisposed: false } && host.ElementCount >= requiredElements)
                return true;

            if (host != null)
            {
                var old = host;
                host = null;
                try { old.Dispose(); }
                catch (Exception ex) { Trace.TraceWarning($"Glacier.Plot CUDA PinnedHostBuffer dispose warning: {ex.Message}"); }
            }

            try
            {
                host = PinnedHostBuffer<float>.AllocateCuda(requiredElements, deviceMapped: false);
                return true;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot CUDA PinnedHostBuffer.AllocateCuda({requiredElements}) failed: {ex.Message}");
                return false;
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            if (Stream != IntPtr.Zero)
            {
                IntPtr stream = Stream;
                Stream = IntPtr.Zero;
                try
                {
                    int syncRes = CuDriver.StreamSynchronize(stream);
                    if (syncRes != 0)
                        Trace.TraceWarning($"Glacier.Plot CUDA StreamSynchronize on dispose failed with status {syncRes}.");
                }
                catch (Exception ex)
                {
                    Trace.TraceWarning($"Glacier.Plot CUDA StreamSynchronize exception: {ex.GetType().Name}: {ex.Message}");
                }
                try
                {
                    int destroyRes = CuDriver.StreamDestroy(stream);
                    if (destroyRes != 0)
                        Trace.TraceWarning($"Glacier.Plot CUDA StreamDestroy failed with status {destroyRes}.");
                }
                catch (Exception ex)
                {
                    Trace.TraceWarning($"Glacier.Plot CUDA StreamDestroy exception: {ex.GetType().Name}: {ex.Message}");
                }
            }

            DisposeSafe(ref B0);
            DisposeSafe(ref B1);
            DisposeSafe(ref B2);
            DisposeSafe(ref B3);
            DisposeSafe(ref B4);
            DisposeSafe(ref H0);
            DisposeSafe(ref H1);
            DisposeSafe(ref H2);
            DisposeSafe(ref H3);
            DisposeSafe(ref H4);
        }

        private static void DisposeSafe<T>(ref T? res) where T : class, IDisposable
        {
            if (res == null) return;
            var r = res;
            res = null;
            try { r.Dispose(); }
            catch (Exception ex) { Trace.TraceWarning($"Glacier.Plot CUDA resource dispose warning: {ex.Message}"); }
        }
    }

    internal static CudaStreamSlot? RentCudaSlot()
    {
        if (s_simulateExecutionFailure.Value)
        {
            Trace.TraceWarning("Glacier.Plot CUDA simulated execution failure in RentCudaSlot.");
            return null;
        }

        CudaStreamSlot? slot = null;
        lock (s_cudaPoolLock)
        {
            if (s_freeCudaSlots.Count > 0)
            {
                slot = s_freeCudaSlots.Pop();
                s_pooledIdleCudaBytes -= slot.TotalAllocatedBytes;
            }
            s_inUseCudaSlots++;
        }

        if (slot != null)
            return slot;

        int streamRes = CuDriver.StreamCreate(out IntPtr stream, CuDriver.CU_STREAM_NON_BLOCKING);
        if (streamRes != 0 || stream == IntPtr.Zero)
        {
            Trace.TraceWarning($"Glacier.Plot CUDA StreamCreate failed with status {streamRes}.");
            lock (s_cudaPoolLock)
            {
                s_inUseCudaSlots--;
                Monitor.PulseAll(s_cudaPoolLock);
            }
            return null;
        }

        return new CudaStreamSlot(stream);
    }

    internal static void ReturnCudaSlot(CudaStreamSlot slot, bool poison = false)
    {
        bool shouldDispose = poison;
        nuint slotBytes = slot.TotalAllocatedBytes;

        lock (s_cudaPoolLock)
        {
            if (!shouldDispose &&
                (s_freeCudaSlots.Count >= MaxPooledSlots ||
                 slotBytes > MaxIdleSlotBytes ||
                 s_pooledIdleCudaBytes + slotBytes > MaxTotalIdlePoolBytes))
            {
                shouldDispose = true;
            }

            if (!shouldDispose)
            {
                s_freeCudaSlots.Push(slot);
                s_pooledIdleCudaBytes += slotBytes;
            }

            s_inUseCudaSlots--;
            Monitor.PulseAll(s_cudaPoolLock);
        }

        if (shouldDispose)
            slot.Dispose();
    }

    private static void DrainIdleCudaSlots()
    {
        List<CudaStreamSlot>? toDispose = null;
        lock (s_cudaPoolLock)
        {
            if (s_freeCudaSlots.Count > 0)
            {
                toDispose = new List<CudaStreamSlot>(s_freeCudaSlots.Count);
                while (s_freeCudaSlots.Count > 0)
                    toDispose.Add(s_freeCudaSlots.Pop());
                s_pooledIdleCudaBytes = 0;
            }
        }

        if (toDispose != null)
        {
            foreach (var idle in toDispose)
                idle.Dispose();
        }
    }

    #endregion

    #region AMD HIP Stream Slot Pool & Kernel Handles

    internal sealed class HipStreamSlot : IDisposable
    {
        public IntPtr Stream;
        private bool _disposed;

        public HipStreamSlot(IntPtr stream)
        {
            Stream = stream;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (Stream != IntPtr.Zero)
            {
                IntPtr s = Stream;
                Stream = IntPtr.Zero;
                try
                {
                    if (HipDriver.IsAvailable())
                    {
                        HipDriver.StreamSynchronize(s);
                        HipDriver.StreamDestroy(s);
                    }
                }
                catch (Exception ex)
                {
                    Trace.TraceWarning($"Glacier.Plot HIP Stream dispose warning: {ex.Message}");
                }
            }
        }
    }

    internal static IntPtr HipMinMaxFn => s_hipFnMinMax;
    internal static IntPtr HipTransformCoordsFn => s_hipFnTransformCoords;
    internal static IntPtr HipBucketAvgsFn => s_hipFnBucketAvgs;
    internal static IntPtr HipKde1DFn => s_hipFnKde1D;
    internal static IntPtr HipKde2DFn => s_hipFnKde2D;

    internal static HipStreamSlot? RentHipSlot()
    {
        if (s_simulateExecutionFailure.Value)
        {
            Trace.TraceWarning("Glacier.Plot HIP simulated execution failure in RentHipSlot.");
            return null;
        }

        HipStreamSlot? slot = null;
        lock (s_hipPoolLock)
        {
            if (s_freeHipSlots.Count > 0)
                slot = s_freeHipSlots.Pop();
            s_inUseHipSlots++;
        }

        if (slot != null)
            return slot;

        int streamRes = HipDriver.StreamCreateWithFlags(out IntPtr stream, HipDriver.HIP_STREAM_NON_BLOCKING);
        if (streamRes != 0 || stream == IntPtr.Zero)
        {
            Trace.TraceWarning($"Glacier.Plot HIP StreamCreateWithFlags failed with status {streamRes}.");
            lock (s_hipPoolLock)
            {
                s_inUseHipSlots--;
                Monitor.PulseAll(s_hipPoolLock);
            }
            return null;
        }

        return new HipStreamSlot(stream);
    }

    internal static void ReturnHipSlot(HipStreamSlot slot, bool poison = false)
    {
        bool shouldDispose = poison;
        lock (s_hipPoolLock)
        {
            if (!shouldDispose && s_freeHipSlots.Count >= MaxPooledSlots)
                shouldDispose = true;

            if (!shouldDispose)
                s_freeHipSlots.Push(slot);

            s_inUseHipSlots--;
            Monitor.PulseAll(s_hipPoolLock);
        }

        if (shouldDispose)
            slot.Dispose();
    }

    #endregion

    #region Vulkan Backend State & Push Constants

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    internal struct VulkanMinMaxPushConstants
    {
        public int TotalPoints;
        public int TargetPixelWidth;
        public float BucketSize;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    internal struct VulkanTransformPushConstants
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
    internal struct VulkanBucketAvgsPushConstants
    {
        public int TotalPoints;
        public int NumBuckets;
        public float BucketSize;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    internal struct VulkanKde1DPushConstants
    {
        public int NumSamples;
        public int NumGrid;
        public float InvH2;
        public float NormFactor;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    internal struct VulkanKde2DPushConstants
    {
        public int NumSamples;
        public int Nx;
        public int Ny;
        public float InvHx2;
        public float InvHy2;
        public float NormFactor;
    }

    internal sealed class VulkanBackendState : IDisposable
    {
        public required VulkanEngine Engine;
        public required GpuBufferPool<float> BufferPool;
        public required VulkanComputePipeline PipeMinMax;
        public required VulkanComputePipeline PipeTransform;
        public required VulkanComputePipeline PipeBucketAvgs;
        public required VulkanComputePipeline PipeKde1D;
        public required VulkanComputePipeline PipeKde2D;
        public object DispatchLock => s_vkDispatchLock;

        public void Dispose()
        {
            TryCleanup(() => PipeMinMax.Dispose(), "Vulkan", "Dispose(PipeMinMax)");
            TryCleanup(() => PipeTransform.Dispose(), "Vulkan", "Dispose(PipeTransform)");
            TryCleanup(() => PipeBucketAvgs.Dispose(), "Vulkan", "Dispose(PipeBucketAvgs)");
            TryCleanup(() => PipeKde1D.Dispose(), "Vulkan", "Dispose(PipeKde1D)");
            TryCleanup(() => PipeKde2D.Dispose(), "Vulkan", "Dispose(PipeKde2D)");
            TryCleanup(() => BufferPool.Dispose(), "Vulkan", "Dispose(BufferPool)");
            TryCleanup(() => Engine.Dispose(), "Vulkan", "Dispose(Engine)");
        }
    }

    internal static bool IsSimulatedExecutionFailure => s_simulateExecutionFailure.Value;

    #endregion

    #region Initialization & Teardown

    private static bool EnsureNvidiaInitialized()
    {
        if (Volatile.Read(ref s_nvidiaInitialized))
            return Volatile.Read(ref s_nvidiaAvailable);

        lock (s_nvInitLock)
        {
            if (s_nvidiaInitialized)
                return s_nvidiaAvailable;

            try
            {
                if (!CuDriver.IsAvailable())
                {
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                int initRes = CuDriver.Init(0);
                if (initRes != 0 || CuDriver.DeviceGet(out int dev, 0) != 0)
                {
                    Trace.TraceWarning($"Glacier.Plot CUDA Init/DeviceGet failed (init={initRes}).");
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                if (CuDriver.DeviceGetAttribute(out int major, 75, dev) != 0 ||
                    CuDriver.DeviceGetAttribute(out int minor, 76, dev) != 0)
                {
                    Trace.TraceWarning("Glacier.Plot CUDA DeviceGetAttribute failed for compute capability.");
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                string targetArch = $"sm_{major}{minor}";
                int ctxRes = CuDriver.CtxCreate(out s_cuContext, 0, dev);
                if (ctxRes != 0 || s_cuContext == IntPtr.Zero)
                {
                    Trace.TraceWarning($"Glacier.Plot CUDA CtxCreate failed with status {ctxRes}.");
                    s_cuContext = IntPtr.Zero;
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                string plotPtx = KernelCompiler.NormalizePtxDirectives(GpuPlotKernels.PtxSource, targetArch);
                byte[] plotPtxBytes = Encoding.UTF8.GetBytes(plotPtx + "\0");
                int plotModRes = CuDriver.ModuleLoadData(out s_plotModule, plotPtxBytes);
                if (plotModRes != 0 || s_plotModule == IntPtr.Zero)
                {
                    Trace.TraceWarning($"Glacier.Plot CUDA ModuleLoadData(plot) failed with status {plotModRes}.");
                    s_plotModule = IntPtr.Zero;
                    RollbackNvidiaInit();
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                string statsPtx = KernelCompiler.NormalizePtxDirectives(GpuStatsKernels.PtxSource, targetArch);
                byte[] statsPtxBytes = Encoding.UTF8.GetBytes(statsPtx + "\0");
                int statsModRes = CuDriver.ModuleLoadData(out s_statsModule, statsPtxBytes);
                if (statsModRes != 0 || s_statsModule == IntPtr.Zero)
                {
                    Trace.TraceWarning($"Glacier.Plot CUDA ModuleLoadData(stats) failed with status {statsModRes}.");
                    s_statsModule = IntPtr.Zero;
                    RollbackNvidiaInit();
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                if (CuDriver.ModuleGetFunction(out s_fnMinMax, s_plotModule, "plot_minmax_decimate_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnTransformCoords, s_plotModule, "plot_transform_coords_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnBucketAvgs, s_plotModule, "plot_lttb_bucket_averages_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnKde1D, s_statsModule, "statsviz_kde_evaluate_fp32") != 0 ||
                    CuDriver.ModuleGetFunction(out s_fnKde2D, s_statsModule, "statsviz_kde2d_evaluate_fp32") != 0 ||
                    s_fnMinMax == IntPtr.Zero ||
                    s_fnTransformCoords == IntPtr.Zero ||
                    s_fnBucketAvgs == IntPtr.Zero ||
                    s_fnKde1D == IntPtr.Zero ||
                    s_fnKde2D == IntPtr.Zero)
                {
                    Trace.TraceWarning("Glacier.Plot CUDA ModuleGetFunction failed for one or more embedded PTX kernels.");
                    RollbackNvidiaInit();
                    Volatile.Write(ref s_nvidiaAvailable, false);
                    return false;
                }

                Volatile.Write(ref s_nvidiaAvailable, true);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot CUDA initialization failed: {ex.GetType().Name}: {ex.Message}");
                RollbackNvidiaInit();
                Volatile.Write(ref s_nvidiaAvailable, false);
            }
            finally
            {
                Volatile.Write(ref s_nvidiaInitialized, true);
            }

            return Volatile.Read(ref s_nvidiaAvailable);
        }
    }

    private static bool EnsureHipInitialized()
    {
        if (Volatile.Read(ref s_hipInitialized))
            return Volatile.Read(ref s_hipAvailable);

        lock (s_amdInitLock)
        {
            if (s_hipInitialized)
                return s_hipAvailable;

            try
            {
                if (!HipDriver.IsAvailable())
                {
                    Volatile.Write(ref s_hipAvailable, false);
                    return false;
                }

                byte[]? hsaco = LoadEmbeddedHipHsaco();
                if (hsaco is null || hsaco.Length == 0)
                {
                    Volatile.Write(ref s_hipAvailable, false);
                    return false;
                }

                var amdEngine = new AmdRdnaEngine();
                amdEngine.Initialize();
                s_amdEngine = amdEngine;
                s_hipBufferPool = new GpuBufferPool<float>(amdEngine);

                HsacoValidationResult validation = HsacoBundle.ValidateCov5(hsaco, amdEngine.GcnArchName);
                if (!validation.IsValid)
                {
                    Trace.TraceWarning($"Glacier.Plot HSACO validation warning: {validation.DiagnosticMessage}");
                    RollbackHipInit();
                    Volatile.Write(ref s_hipAvailable, false);
                    return false;
                }

                s_hipModule = amdEngine.LoadModuleForCurrentArch(hsaco);
                s_hipFnMinMax = amdEngine.GetFunction(s_hipModule, "plot_minmax_decimate_fp32");
                s_hipFnTransformCoords = amdEngine.GetFunction(s_hipModule, "plot_transform_coords_fp32");
                s_hipFnBucketAvgs = amdEngine.GetFunction(s_hipModule, "plot_lttb_bucket_averages_fp32");
                s_hipFnKde1D = amdEngine.GetFunction(s_hipModule, "statsviz_kde_evaluate_fp32");
                s_hipFnKde2D = amdEngine.GetFunction(s_hipModule, "statsviz_kde2d_evaluate_fp32");

                Volatile.Write(ref s_hipAvailable, true);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot AMD HIP initialization failed: {ex.GetType().Name}: {ex.Message}");
                RollbackHipInit();
                Volatile.Write(ref s_hipAvailable, false);
            }
            finally
            {
                Volatile.Write(ref s_hipInitialized, true);
            }

            return Volatile.Read(ref s_hipAvailable);
        }
    }

    private static bool EnsureVulkanInitialized()
    {
        if (Volatile.Read(ref s_vkInitialized))
            return Volatile.Read(ref s_vkAvailable);

        lock (s_vkInitLock)
        {
            if (s_vkInitialized)
                return s_vkAvailable;

            try
            {
                if (!VulkanDriver.IsAvailable() || !VulkanContext.IsSupported)
                {
                    Volatile.Write(ref s_vkAvailable, false);
                    return false;
                }

                var devices = VulkanContext.EnumerateDevices();
                if (devices.Count == 0)
                {
                    Volatile.Write(ref s_vkAvailable, false);
                    return false;
                }

                int primaryOrdinal = -1;
                int amdOrdinal = -1;
                int discreteFallbackOrdinal = -1;

                foreach (var dev in devices)
                {
                    if (dev.DeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_CPU)
                        continue;

                    if (primaryOrdinal < 0)
                        primaryOrdinal = dev.Ordinal;
                    if (dev.DeviceType == VulkanDriver.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && discreteFallbackOrdinal < 0)
                        discreteFallbackOrdinal = dev.Ordinal;

                    string lower = dev.Name.ToLowerInvariant();
                    if (amdOrdinal < 0 && (dev.VendorId == 0x1002 || lower.Contains("amd") || lower.Contains("radeon")))
                        amdOrdinal = dev.Ordinal;
                }

                if (discreteFallbackOrdinal >= 0)
                    primaryOrdinal = discreteFallbackOrdinal;

                if (primaryOrdinal < 0)
                {
                    Volatile.Write(ref s_vkAvailable, false);
                    return false;
                }

                s_vkPrimary = CreateVulkanBackendState(primaryOrdinal);
                if (amdOrdinal >= 0)
                {
                    s_vkAmd = amdOrdinal == primaryOrdinal
                        ? s_vkPrimary
                        : CreateVulkanBackendState(amdOrdinal);
                }

                Volatile.Write(ref s_vkAvailable, s_vkPrimary is not null);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                Trace.TraceWarning($"Glacier.Plot Vulkan initialization failed: {ex.GetType().Name}: {ex.Message}");
                RollbackVulkanInit();
                Volatile.Write(ref s_vkAvailable, false);
            }
            finally
            {
                Volatile.Write(ref s_vkInitialized, true);
            }

            return Volatile.Read(ref s_vkAvailable);
        }
    }

    private static VulkanBackendState CreateVulkanBackendState(int deviceOrdinal)
    {
        var engine = new VulkanEngine(deviceOrdinal);
        try
        {
            engine.Initialize();
            var pool = new GpuBufferPool<float>(engine);
            var pMinMax = engine.CreateComputePipeline(
                VulkanPlotShaders.PlotMinMaxDecimateFp32Spirv, 4, (uint)sizeof(VulkanMinMaxPushConstants));
            var pTransform = engine.CreateComputePipeline(
                VulkanPlotShaders.PlotTransformCoordsFp32Spirv, 4, (uint)sizeof(VulkanTransformPushConstants));
            var pBucket = engine.CreateComputePipeline(
                VulkanPlotShaders.PlotLttbBucketAveragesFp32Spirv, 4, (uint)sizeof(VulkanBucketAvgsPushConstants));
            var pKde1D = engine.CreateComputePipeline(
                VulkanPlotShaders.StatsVizKdeEvaluateFp32Spirv, 3, (uint)sizeof(VulkanKde1DPushConstants));
            var pKde2D = engine.CreateComputePipeline(
                VulkanPlotShaders.StatsVizKde2DEvaluateFp32Spirv, 5, (uint)sizeof(VulkanKde2DPushConstants));

            return new VulkanBackendState
            {
                Engine = engine,
                BufferPool = pool,
                PipeMinMax = pMinMax,
                PipeTransform = pTransform,
                PipeBucketAvgs = pBucket,
                PipeKde1D = pKde1D,
                PipeKde2D = pKde2D
            };
        }
        catch
        {
            engine.Dispose();
            throw;
        }
    }

    private static byte[]? LoadEmbeddedHipHsaco()
    {
        var asm = typeof(GpuPlotContext).Assembly;
        foreach (string resName in asm.GetManifestResourceNames())
        {
            if (resName.EndsWith(EmbeddedHipHsacoSuffix, StringComparison.OrdinalIgnoreCase))
            {
                using Stream? stream = asm.GetManifestResourceStream(resName);
                if (stream is null) return null;
                byte[] bytes = new byte[stream.Length];
                stream.ReadExactly(bytes);
                return bytes;
            }
        }

        string diskPath = Path.Combine(AppContext.BaseDirectory, "Kernels", EmbeddedHipHsacoSuffix);
        return File.Exists(diskPath) ? File.ReadAllBytes(diskPath) : null;
    }

    private static void RollbackNvidiaInit()
    {
        s_fnMinMax = IntPtr.Zero;
        s_fnTransformCoords = IntPtr.Zero;
        s_fnBucketAvgs = IntPtr.Zero;
        s_fnKde1D = IntPtr.Zero;
        s_fnKde2D = IntPtr.Zero;

        if (s_plotModule != IntPtr.Zero)
        {
            IntPtr mod = s_plotModule;
            s_plotModule = IntPtr.Zero;
            TryCleanup(() => CuDriver.ModuleUnload(mod), "CUDA", "ModuleUnload(plot)");
        }

        if (s_statsModule != IntPtr.Zero)
        {
            IntPtr mod = s_statsModule;
            s_statsModule = IntPtr.Zero;
            TryCleanup(() => CuDriver.ModuleUnload(mod), "CUDA", "ModuleUnload(stats)");
        }

        if (s_cuContext != IntPtr.Zero)
        {
            IntPtr ctx = s_cuContext;
            s_cuContext = IntPtr.Zero;
            TryCleanup(() => CuDriver.CtxDestroy(ctx), "CUDA", "CtxDestroy");
        }
    }

    private static void RollbackHipInit()
    {
        s_hipFnMinMax = IntPtr.Zero;
        s_hipFnTransformCoords = IntPtr.Zero;
        s_hipFnBucketAvgs = IntPtr.Zero;
        s_hipFnKde1D = IntPtr.Zero;
        s_hipFnKde2D = IntPtr.Zero;

        if (s_hipModule != IntPtr.Zero && s_amdEngine is { IsInitialized: true })
        {
            IntPtr mod = s_hipModule;
            s_hipModule = IntPtr.Zero;
            TryCleanup(() => s_amdEngine.UnloadModule(mod), "HIP", "UnloadModule");
        }

        if (s_hipBufferPool is not null)
        {
            var pool = s_hipBufferPool;
            s_hipBufferPool = null;
            TryCleanup(() => pool.Dispose(), "HIP", "BufferPool.Dispose");
        }

        if (s_amdEngine is not null)
        {
            var eng = s_amdEngine;
            s_amdEngine = null;
            TryCleanup(() => eng.Dispose(), "HIP", "Engine.Dispose");
        }
    }

    private static void RollbackVulkanInit()
    {
        if (s_vkAmd is not null && !ReferenceEquals(s_vkAmd, s_vkPrimary))
        {
            var amd = s_vkAmd;
            s_vkAmd = null;
            TryCleanup(() => amd.Dispose(), "Vulkan", "Dispose(Amd)");
        }
        s_vkAmd = null;

        if (s_vkPrimary is not null)
        {
            var primary = s_vkPrimary;
            s_vkPrimary = null;
            TryCleanup(() => primary.Dispose(), "Vulkan", "Dispose(Primary)");
        }
    }

    private static void TryCleanup(Action action, string backend, string operation)
    {
        try { action(); }
        catch (Exception ex) { Trace.TraceWarning($"Glacier.Plot {backend} {operation} warning: {ex.GetType().Name}: {ex.Message}"); }
    }

    /// <summary>
    /// Releases all pooled CUDA, AMD HIP, and Vulkan buffers, streams, pipelines, loaded modules,
    /// and active device contexts. Safe to call multiple times; subsequent GPU calls re-initialize cleanly.
    /// </summary>
    internal static void ReleaseGpuResources()
    {
        s_lifecycleLock.EnterWriteLock();
        try
        {
            lock (s_nvInitLock)
            lock (s_amdInitLock)
            lock (s_vkInitLock)
            {
                // 1. CUDA teardown
                List<CudaStreamSlot> cudaSlotsToDispose;
                lock (s_cudaPoolLock)
                {
                    while (s_inUseCudaSlots > 0)
                        Monitor.Wait(s_cudaPoolLock, 50);

                    cudaSlotsToDispose = new List<CudaStreamSlot>(s_freeCudaSlots.Count);
                    while (s_freeCudaSlots.Count > 0)
                        cudaSlotsToDispose.Add(s_freeCudaSlots.Pop());
                    s_pooledIdleCudaBytes = 0;
                }

                if (s_cuContext != IntPtr.Zero)
                {
                    TryCleanup(() => CuDriver.CtxSetCurrent(s_cuContext), "CUDA", "CtxSetCurrent");
                }

                foreach (var slot in cudaSlotsToDispose)
                    slot.Dispose();

                RollbackNvidiaInit();
                Volatile.Write(ref s_nvidiaAvailable, false);
                Volatile.Write(ref s_nvidiaInitialized, false);

                // 2. AMD HIP teardown
                List<HipStreamSlot> hipSlotsToDispose;
                lock (s_hipPoolLock)
                {
                    while (s_inUseHipSlots > 0)
                        Monitor.Wait(s_hipPoolLock, 50);

                    hipSlotsToDispose = new List<HipStreamSlot>(s_freeHipSlots.Count);
                    while (s_freeHipSlots.Count > 0)
                        hipSlotsToDispose.Add(s_freeHipSlots.Pop());
                }

                foreach (var slot in hipSlotsToDispose)
                    slot.Dispose();

                RollbackHipInit();
                Volatile.Write(ref s_hipAvailable, false);
                Volatile.Write(ref s_hipInitialized, false);

                // 3. Vulkan teardown
                RollbackVulkanInit();
                Volatile.Write(ref s_vkAvailable, false);
                Volatile.Write(ref s_vkInitialized, false);

                // 4. Apple Metal teardown
                if (OperatingSystem.IsMacOS())
                    MetalPlotContext.ReleaseResources();
            }
        }
        finally
        {
            s_lifecycleLock.ExitWriteLock();
        }
    }

    internal static IDisposable BeginTestNvidiaUnavailableScope()
        => new TestSimulationScope(simulateNvidiaUnavailable: true, simulateAmdUnavailable: null, simulateVulkanUnavailable: null, simulateMetalUnavailable: null, simulateExecutionFailure: null);

    internal static IDisposable BeginTestAmdUnavailableScope()
        => new TestSimulationScope(simulateNvidiaUnavailable: null, simulateAmdUnavailable: true, simulateVulkanUnavailable: null, simulateMetalUnavailable: null, simulateExecutionFailure: null);

    internal static IDisposable BeginTestVulkanUnavailableScope()
        => new TestSimulationScope(simulateNvidiaUnavailable: null, simulateAmdUnavailable: null, simulateVulkanUnavailable: true, simulateMetalUnavailable: null, simulateExecutionFailure: null);

    internal static IDisposable BeginTestMetalUnavailableScope()
        => new TestSimulationScope(simulateNvidiaUnavailable: null, simulateAmdUnavailable: null, simulateVulkanUnavailable: null, simulateMetalUnavailable: true, simulateExecutionFailure: null);

    internal static IDisposable BeginTestExecutionFailureScope()
        => new TestSimulationScope(simulateNvidiaUnavailable: null, simulateAmdUnavailable: null, simulateVulkanUnavailable: null, simulateMetalUnavailable: null, simulateExecutionFailure: true);

    private sealed class TestSimulationScope : IDisposable
    {
        private readonly bool _prevNvidiaUnavailable;
        private readonly bool _prevAmdUnavailable;
        private readonly bool _prevVulkanUnavailable;
        private readonly bool _prevMetalUnavailable;
        private readonly bool _prevExecutionFailure;
        private bool _disposed;

        public TestSimulationScope(
            bool? simulateNvidiaUnavailable,
            bool? simulateAmdUnavailable,
            bool? simulateVulkanUnavailable,
            bool? simulateMetalUnavailable,
            bool? simulateExecutionFailure)
        {
            _prevNvidiaUnavailable = s_simulateNvidiaUnavailable.Value;
            _prevAmdUnavailable = s_simulateAmdUnavailable.Value;
            _prevVulkanUnavailable = s_simulateVulkanUnavailable.Value;
            _prevMetalUnavailable = s_simulateMetalUnavailable.Value;
            _prevExecutionFailure = s_simulateExecutionFailure.Value;

            if (simulateNvidiaUnavailable.HasValue)
                s_simulateNvidiaUnavailable.Value = simulateNvidiaUnavailable.Value;
            if (simulateAmdUnavailable.HasValue)
                s_simulateAmdUnavailable.Value = simulateAmdUnavailable.Value;
            if (simulateVulkanUnavailable.HasValue)
                s_simulateVulkanUnavailable.Value = simulateVulkanUnavailable.Value;
            if (simulateMetalUnavailable.HasValue)
                s_simulateMetalUnavailable.Value = simulateMetalUnavailable.Value;
            if (simulateExecutionFailure.HasValue)
                s_simulateExecutionFailure.Value = simulateExecutionFailure.Value;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            s_simulateNvidiaUnavailable.Value = _prevNvidiaUnavailable;
            s_simulateAmdUnavailable.Value = _prevAmdUnavailable;
            s_simulateVulkanUnavailable.Value = _prevVulkanUnavailable;
            s_simulateMetalUnavailable.Value = _prevMetalUnavailable;
            s_simulateExecutionFailure.Value = _prevExecutionFailure;
        }
    }

    #endregion
}
