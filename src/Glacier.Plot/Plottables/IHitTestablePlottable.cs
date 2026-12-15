namespace Glacier.Plot.Plottables;

using Glacier.Plot.Core;

/// <summary>
/// Optional capability interface implemented by plottables that support spatial hit-testing
/// from screen pixel coordinates.
/// </summary>
public interface IHitTestablePlottable : IPlottable
{
    bool TryHitTest(
        float pixelX,
        float pixelY,
        in CoordinateConverter converter,
        float maxRadiusPixels,
        out HitTestResult result);
}
