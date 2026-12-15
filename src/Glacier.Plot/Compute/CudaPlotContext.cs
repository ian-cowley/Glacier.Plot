using System;

namespace Glacier.Plot.Compute;

/// <summary>
/// Compatibility facade delegating to <see cref="GpuPlotContext"/> for internal diagnostics and tests.
/// </summary>
internal static class CudaPlotContext
{
    internal static bool IsNvidiaAvailable => GpuPlotContext.IsNvidiaAvailable;
    internal static bool IsAmdAvailable => GpuPlotContext.IsAmdAvailable;
    internal static bool IsVulkanAvailable => GpuPlotContext.IsVulkanAvailable;
    internal static int PooledSlotCount => GpuPlotContext.PooledSlotCount;

    internal static void ReleaseGpuResources() => GpuPlotContext.ReleaseGpuResources();

    internal static IDisposable BeginTestNvidiaUnavailableScope()
        => GpuPlotContext.BeginTestNvidiaUnavailableScope();

    internal static IDisposable BeginTestAmdUnavailableScope()
        => GpuPlotContext.BeginTestAmdUnavailableScope();

    internal static IDisposable BeginTestVulkanUnavailableScope()
        => GpuPlotContext.BeginTestVulkanUnavailableScope();

    internal static IDisposable BeginTestExecutionFailureScope()
        => GpuPlotContext.BeginTestExecutionFailureScope();
}
