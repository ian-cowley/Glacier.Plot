namespace Glacier.Plot.Plottables;

using System;
using System.Buffers;
using Glacier.Graphics;
using Glacier.Graphics.Vector;
using Glacier.Plot.Core;
using Glacier.Plot.Decimation;

/// <summary>
/// High-speed continuous line plot designed for datasets from tens of points to tens of millions of points.
/// Automatically applies SIMD LTTB / MinMax downsampling directly to VectorPath without intermediate point allocations.
/// Supports zero-allocation in-place data updates via <see cref="UpdateData(ReadOnlySpan{float}, float?, float?)"/>.
/// </summary>
public sealed class SignalPlot : IHitTestablePlottable, IVersionNotifyingPlottable, IDisposable
{
    private ReadOnlyMemory<float> _xMemory;
    private ReadOnlyMemory<float> _yMemory;
    private float[]? _ownedXBuffer;
    private float[]? _ownedYBuffer;
    private int _count;
    private bool _isUniform;
    private float _xStart;
    private float _xStep;
    private AxisLimits _cachedLimits = AxisLimits.Empty;
    private Action? _onChanged;

    // Reusable VectorPath instances
    private readonly VectorPath _path = new();
    private readonly VectorPath _fillPath = new();
    private readonly VectorPath _markerPath = new();

    public string? Label { get; set; }
    public PlotStyle Style { get; set; } = new();
    public DecimationStrategy Decimation { get; set; } = DecimationStrategy.Auto;
    public int PointCount => _count;

    void IVersionNotifyingPlottable.AttachVersionNotifier(Action? onChanged) => _onChanged = onChanged;

    /// <summary>
    /// Creates a signal plot with explicit X and Y coordinates via ReadOnlyMemory without heap array duplication.
    /// </summary>
    public SignalPlot(ReadOnlyMemory<float> x, ReadOnlyMemory<float> y, PlotStyle? style = null)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("X and Y memories must have identical length.");

        _count = x.Length;
        _xMemory = x;
        _yMemory = y;
        _isUniform = false;
        if (style != null) Style = style;
    }

    /// <summary>
    /// Creates a signal plot with uniformly spaced Y coordinates via ReadOnlyMemory (X = xStart + i * xStep).
    /// </summary>
    public SignalPlot(ReadOnlyMemory<float> y, float xStart = 0f, float xStep = 1f, PlotStyle? style = null)
    {
        _count = y.Length;
        _yMemory = y;
        _isUniform = true;
        _xStart = xStart;
        _xStep = xStep;
        if (style != null) Style = style;
    }

    /// <summary>
    /// Creates a signal plot with explicit X and Y arrays without duplication.
    /// </summary>
    public SignalPlot(float[] x, float[] y, PlotStyle? style = null)
        : this((ReadOnlyMemory<float>)x, (ReadOnlyMemory<float>)y, style)
    {
    }

    /// <summary>
    /// Creates a signal plot with uniformly spaced Y array.
    /// </summary>
    public SignalPlot(float[] y, float xStart = 0f, float xStep = 1f, PlotStyle? style = null)
        : this((ReadOnlyMemory<float>)y, xStart, xStep, style)
    {
    }

    /// <summary>
    /// Creates a signal plot with explicit X and Y coordinates.
    /// </summary>
    public SignalPlot(ReadOnlySpan<float> x, ReadOnlySpan<float> y, PlotStyle? style = null)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("X and Y spans must have identical length.");

        _count = x.Length;
        _ownedXBuffer = _count > 0 ? x.ToArray() : Array.Empty<float>();
        _ownedYBuffer = _count > 0 ? y.ToArray() : Array.Empty<float>();
        _xMemory = _ownedXBuffer;
        _yMemory = _ownedYBuffer;
        _isUniform = false;
        if (style != null) Style = style;
    }

    /// <summary>
    /// Creates a signal plot with uniformly spaced Y coordinates (X = xStart + i * xStep).
    /// Eliminates memory allocation for X coordinates.
    /// </summary>
    public SignalPlot(ReadOnlySpan<float> y, float xStart = 0f, float xStep = 1f, PlotStyle? style = null)
    {
        _count = y.Length;
        _ownedYBuffer = _count > 0 ? y.ToArray() : Array.Empty<float>();
        _yMemory = _ownedYBuffer;
        _isUniform = true;
        _xStart = xStart;
        _xStep = xStep;
        if (style != null) Style = style;
    }

    /// <summary>
    /// Updates the signal data in-place with zero-copy <see cref="ReadOnlyMemory{T}"/> uniform series data.
    /// </summary>
    public void UpdateData(ReadOnlyMemory<float> y, float? xStart = null, float? xStep = null)
    {
        _xMemory = ReadOnlyMemory<float>.Empty;
        _yMemory = y;
        _count = y.Length;
        _isUniform = true;
        if (xStart.HasValue) _xStart = xStart.Value;
        if (xStep.HasValue) _xStep = xStep.Value;
        _cachedLimits = AxisLimits.Empty;
        _onChanged?.Invoke();
    }

    /// <summary>
    /// Updates the signal data in-place with zero-copy <see cref="ReadOnlyMemory{T}"/> X and Y series data.
    /// </summary>
    public void UpdateData(ReadOnlyMemory<float> x, ReadOnlyMemory<float> y)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("X and Y memories must have identical length.");

        _xMemory = x;
        _yMemory = y;
        _count = x.Length;
        _isUniform = false;
        _cachedLimits = AxisLimits.Empty;
        _onChanged?.Invoke();
    }

    /// <summary>
    /// Copies <paramref name="y"/> into a reusable internal buffer without heap allocations once capacity is established.
    /// </summary>
    public void UpdateData(ReadOnlySpan<float> y, float? xStart = null, float? xStep = null)
    {
        int len = y.Length;
        if (_ownedYBuffer == null || _ownedYBuffer.Length < len)
        {
            int newCap = _ownedYBuffer == null ? len : Math.Max(len, _ownedYBuffer.Length * 2);
            _ownedYBuffer = newCap > 0 ? new float[newCap] : Array.Empty<float>();
        }

        if (len > 0)
            y.CopyTo(_ownedYBuffer.AsSpan(0, len));

        _xMemory = ReadOnlyMemory<float>.Empty;
        _yMemory = _ownedYBuffer.AsMemory(0, len);
        _count = len;
        _isUniform = true;
        if (xStart.HasValue) _xStart = xStart.Value;
        if (xStep.HasValue) _xStep = xStep.Value;
        _cachedLimits = AxisLimits.Empty;
        _onChanged?.Invoke();
    }

    /// <summary>
    /// Copies <paramref name="x"/> and <paramref name="y"/> into reusable internal buffers without heap allocations once capacity is established.
    /// </summary>
    public void UpdateData(ReadOnlySpan<float> x, ReadOnlySpan<float> y)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("X and Y spans must have identical length.");

        int len = x.Length;
        if (_ownedXBuffer == null || _ownedXBuffer.Length < len)
        {
            int newCap = _ownedXBuffer == null ? len : Math.Max(len, _ownedXBuffer.Length * 2);
            _ownedXBuffer = newCap > 0 ? new float[newCap] : Array.Empty<float>();
        }
        if (_ownedYBuffer == null || _ownedYBuffer.Length < len)
        {
            int newCap = _ownedYBuffer == null ? len : Math.Max(len, _ownedYBuffer.Length * 2);
            _ownedYBuffer = newCap > 0 ? new float[newCap] : Array.Empty<float>();
        }

        if (len > 0)
        {
            x.CopyTo(_ownedXBuffer.AsSpan(0, len));
            y.CopyTo(_ownedYBuffer.AsSpan(0, len));
        }

        _xMemory = _ownedXBuffer.AsMemory(0, len);
        _yMemory = _ownedYBuffer.AsMemory(0, len);
        _count = len;
        _isUniform = false;
        _cachedLimits = AxisLimits.Empty;
        _onChanged?.Invoke();
    }

    public AxisLimits GetLimits()
    {
        if (_cachedLimits.IsValid) return _cachedLimits;

        if (_count == 0)
        {
            _cachedLimits = AxisLimits.Default;
            return _cachedLimits;
        }

        if (_isUniform)
        {
            _cachedLimits = AxisLimits.FromDataUniform(_yMemory.Span[.._count], _xStart, _xStep);
        }
        else
        {
            _cachedLimits = AxisLimits.FromData(_xMemory.Span[.._count], _yMemory.Span[.._count]);
        }

        return _cachedLimits;
    }

    public bool TryHitTest(
        float pixelX,
        float pixelY,
        in CoordinateConverter converter,
        float maxRadiusPixels,
        out HitTestResult result)
    {
        result = default;
        if (_count == 0 || maxRadiusPixels < 0f) return false;

        var ySpan = _yMemory.Span[.._count];
        float maxDistSq = maxRadiusPixels * maxRadiusPixels;
        float bestDistSq = float.MaxValue;
        int bestIdx = -1;
        float bestDataX = 0f, bestDataY = 0f, bestPx = 0f, bestPy = 0f;

        if (_isUniform && _xStep > 0f)
        {
            double dataXMin = converter.GetDataX(pixelX - maxRadiusPixels);
            double dataXMax = converter.GetDataX(pixelX + maxRadiusPixels);
            int iStart = Math.Clamp((int)Math.Floor((dataXMin - _xStart) / _xStep) - 1, 0, _count - 1);
            int iEnd = Math.Clamp((int)Math.Ceiling((dataXMax - _xStart) / _xStep) + 1, 0, _count - 1);
            if (iStart > iEnd) (iStart, iEnd) = (iEnd, iStart);

            for (int i = iStart; i <= iEnd; i++)
            {
                float dxVal = _xStart + i * _xStep;
                float dyVal = ySpan[i];
                float px = converter.GetPixelX(dxVal);
                float py = converter.GetPixelY(dyVal);
                float distSq = (px - pixelX) * (px - pixelX) + (py - pixelY) * (py - pixelY);
                if (distSq <= maxDistSq && distSq < bestDistSq)
                {
                    bestDistSq = distSq;
                    bestIdx = i;
                    bestDataX = dxVal;
                    bestDataY = dyVal;
                    bestPx = px;
                    bestPy = py;
                }
            }
        }
        else if (_isUniform)
        {
            for (int i = 0; i < _count; i++)
            {
                float dxVal = _xStart + i * _xStep;
                float dyVal = ySpan[i];
                float px = converter.GetPixelX(dxVal);
                float py = converter.GetPixelY(dyVal);
                float distSq = (px - pixelX) * (px - pixelX) + (py - pixelY) * (py - pixelY);
                if (distSq <= maxDistSq && distSq < bestDistSq)
                {
                    bestDistSq = distSq;
                    bestIdx = i;
                    bestDataX = dxVal;
                    bestDataY = dyVal;
                    bestPx = px;
                    bestPy = py;
                }
            }
        }
        else
        {
            var xSpan = _xMemory.Span[.._count];
            for (int i = 0; i < _count; i++)
            {
                float dxVal = xSpan[i];
                float dyVal = ySpan[i];
                float px = converter.GetPixelX(dxVal);
                float py = converter.GetPixelY(dyVal);
                float distSq = (px - pixelX) * (px - pixelX) + (py - pixelY) * (py - pixelY);
                if (distSq <= maxDistSq && distSq < bestDistSq)
                {
                    bestDistSq = distSq;
                    bestIdx = i;
                    bestDataX = dxVal;
                    bestDataY = dyVal;
                    bestPx = px;
                    bestPy = py;
                }
            }
        }

        if (bestIdx < 0) return false;

        result = new HitTestResult(
            this,
            bestIdx,
            bestDataX,
            bestDataY,
            bestPx,
            bestPy,
            MathF.Sqrt(bestDistSq),
            Label);
        return true;
    }

    public void Render(IGraphicsCanvas canvas, CoordinateConverter converter, PlotTheme theme)
    {
        if (_count < 2) return;

        int targetPixels = Math.Max(100, (int)Math.Ceiling(converter.Dimensions.DataWidth));
        bool shouldDecimate = Decimation != DecimationStrategy.None && _count > targetPixels * 2;
        bool useMinMax = shouldDecimate &&
                         (Decimation == DecimationStrategy.MinMax ||
                          (Decimation == DecimationStrategy.Auto && _count > targetPixels * 50));

        double baselineDataY = Math.Max(0.0, converter.Limits.YMin);
        float baselinePy = converter.GetPixelY(baselineDataY);

        _path.Clear();
        _fillPath.Clear();

        if (shouldDecimate)
        {
            if (useMinMax)
            {
                VectorPath? fillTarget = Style.IsFilled ? _fillPath : null;
                if (_isUniform)
                    MinMaxKernels.DownsampleUniformToPath(_yMemory.Span[.._count], _xStart, _xStep, targetPixels, converter, _path, fillTarget, baselineDataY);
                else
                    MinMaxKernels.DownsampleToPath(_xMemory.Span[.._count], _yMemory.Span[.._count], targetPixels, converter, _path, fillTarget, baselineDataY);

                if (Style.IsFilled && _fillPath.PointCount >= 2)
                {
                    float firstPx = _fillPath.Points[0].X;
                    float lastPx = _fillPath.Points[^1].X;
                    _fillPath.LineTo(lastPx, baselinePy);
                    _fillPath.LineTo(firstPx, baselinePy);
                    _fillPath.Close();
                    canvas.FillPath(_fillPath, new Paint(Style.Color.WithAlpha(Style.FillAlpha), PaintStyle.Fill));
                }
            }
            else
            {
                if (_isUniform)
                    LttbKernels.DownsampleUniformToPath(_yMemory.Span[.._count], _xStart, _xStep, targetPixels, converter, _path);
                else
                    LttbKernels.DownsampleToPath(_xMemory.Span[.._count], _yMemory.Span[.._count], targetPixels, converter, _path);
            }
        }
        else
        {
            var ySpan = _yMemory.Span[.._count];
            if (_isUniform)
            {
                if (_count >= 256)
                {
                    float[] xData = ArrayPool<float>.Shared.Rent(_count);
                    float[] pxBuf = ArrayPool<float>.Shared.Rent(_count);
                    float[] pyBuf = ArrayPool<float>.Shared.Rent(_count);
                    try
                    {
                        for (int i = 0; i < _count; i++) xData[i] = _xStart + i * _xStep;
                        converter.TransformCoordinates(xData.AsSpan(0, _count), ySpan, pxBuf.AsSpan(0, _count), pyBuf.AsSpan(0, _count));
                        _path.MoveTo(pxBuf[0], pyBuf[0]);
                        for (int i = 1; i < _count; i++) _path.LineTo(pxBuf[i], pyBuf[i]);
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(xData);
                        ArrayPool<float>.Shared.Return(pxBuf);
                        ArrayPool<float>.Shared.Return(pyBuf);
                    }
                }
                else
                {
                    _path.MoveTo(converter.GetPixelX(_xStart), converter.GetPixelY(ySpan[0]));
                    for (int i = 1; i < _count; i++)
                    {
                        _path.LineTo(converter.GetPixelX(_xStart + i * _xStep), converter.GetPixelY(ySpan[i]));
                    }
                }
            }
            else
            {
                var xSpan = _xMemory.Span[.._count];
                if (_count >= 256)
                {
                    float[] pxBuf = ArrayPool<float>.Shared.Rent(_count);
                    float[] pyBuf = ArrayPool<float>.Shared.Rent(_count);
                    try
                    {
                        converter.TransformCoordinates(xSpan, ySpan, pxBuf.AsSpan(0, _count), pyBuf.AsSpan(0, _count));
                        _path.MoveTo(pxBuf[0], pyBuf[0]);
                        for (int i = 1; i < _count; i++) _path.LineTo(pxBuf[i], pyBuf[i]);
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(pxBuf);
                        ArrayPool<float>.Shared.Return(pyBuf);
                    }
                }
                else
                {
                    _path.MoveTo(converter.GetPixelX(xSpan[0]), converter.GetPixelY(ySpan[0]));
                    for (int i = 1; i < _count; i++)
                    {
                        _path.LineTo(converter.GetPixelX(xSpan[i]), converter.GetPixelY(ySpan[i]));
                    }
                }
            }
        }

        // Fill under curve if enabled (non-MinMax path: contiguous polyline in _path)
        if (Style.IsFilled && !useMinMax && _path.PointCount >= 2)
        {
            _fillPath.AddPath(_path);

            float lastX = _isUniform ? _xStart + (_count - 1) * _xStep : _xMemory.Span[_count - 1];
            float firstX = _isUniform ? _xStart : _xMemory.Span[0];

            float lastPx = converter.GetPixelX(lastX);
            float firstPx = converter.GetPixelX(firstX);

            _fillPath.LineTo(lastPx, baselinePy);
            _fillPath.LineTo(firstPx, baselinePy);
            _fillPath.Close();

            canvas.FillPath(_fillPath, new Paint(Style.Color.WithAlpha(Style.FillAlpha), PaintStyle.Fill));
        }

        // Stroke line
        canvas.DrawPath(_path, new Paint(
            Style.Color,
            PaintStyle.Stroke,
            Style.StrokeWidth,
            StrokeJoin.Round,
            StrokeCap.Round));

        // Optional markers (for small point sets)
        if (Style.Marker != MarkerShape.None && _count <= 500)
        {
            _markerPath.Clear();
            float r = Style.MarkerSize * 0.5f;
            var ySpan = _yMemory.Span;

            for (int i = 0; i < _count; i++)
            {
                float xVal = _isUniform ? _xStart + i * _xStep : _xMemory.Span[i];
                float px = converter.GetPixelX(xVal);
                float py = converter.GetPixelY(ySpan[i]);

                if (Style.Marker == MarkerShape.Circle)
                    _markerPath.AddCircle(px, py, r);
                else if (Style.Marker == MarkerShape.Square)
                    _markerPath.AddRect(px - r, py - r, r * 2, r * 2);
            }

            if (_markerPath.PointCount > 0)
            {
                canvas.FillPath(_markerPath, new Paint(Style.Color, PaintStyle.Fill));
            }
        }
    }

    public void Dispose()
    {
        _path.Clear();
        _fillPath.Clear();
        _markerPath.Clear();
        _onChanged = null;
    }
}
