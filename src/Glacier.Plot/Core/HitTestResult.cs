namespace Glacier.Plot.Core;

using Glacier.Plot.Plottables;

/// <summary>
/// Result returned by interactive hit-testing on a <see cref="Figures.Figure"/>.
/// </summary>
public readonly record struct HitTestResult(
    IPlottable Plottable,
    int PointIndex,
    float DataX,
    float DataY,
    float PixelX,
    float PixelY,
    float DistancePixels,
    string? Label = null);
