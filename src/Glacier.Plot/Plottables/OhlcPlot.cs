namespace Glacier.Plot.Plottables;

using System;
using Glacier.Graphics;
using Glacier.Graphics.Vector;
using Glacier.Plot.Core;

/// <summary>
/// Immutable OHLC price bar for financial charting.
/// </summary>
public readonly record struct OhlcBar(float X, float Open, float High, float Low, float Close);

/// <summary>
/// Financial Open-High-Low-Close (OHLC) bar chart plottable with batched vector rendering,
/// in-place <see cref="UpdateData(ReadOnlySpan{OhlcBar})"/> support, and spatial hit-testing.
/// </summary>
public sealed class OhlcPlot : IHitTestablePlottable, IVersionNotifyingPlottable, IDisposable
{
    private float[] _x;
    private float[] _open;
    private float[] _high;
    private float[] _low;
    private float[] _close;
    private int _count;
    private AxisLimits _cachedLimits = AxisLimits.Empty;
    private Action? _onChanged;

    private readonly VectorPath _bullPath = new();
    private readonly VectorPath _bearPath = new();

    public string? Label { get; set; }
    public PlotStyle Style { get; set; } = new() { Color = Colors.Emerald, StrokeWidth = 2.0f };
    public Rgba32 BullishColor { get; set; } = Colors.Emerald;
    public Rgba32 BearishColor { get; set; } = Colors.Crimson;
    public float? TickWidth { get; set; }
    public int Count => _count;

    void IVersionNotifyingPlottable.AttachVersionNotifier(Action? onChanged) => _onChanged = onChanged;

    public OhlcPlot(ReadOnlySpan<OhlcBar> bars, PlotStyle? style = null)
    {
        _count = bars.Length;
        _x = new float[_count];
        _open = new float[_count];
        _high = new float[_count];
        _low = new float[_count];
        _close = new float[_count];
        for (int i = 0; i < _count; i++)
        {
            _x[i] = bars[i].X;
            _open[i] = bars[i].Open;
            _high[i] = bars[i].High;
            _low[i] = bars[i].Low;
            _close[i] = bars[i].Close;
        }
        if (style != null) Style = style;
    }

    public OhlcPlot(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> open,
        ReadOnlySpan<float> high,
        ReadOnlySpan<float> low,
        ReadOnlySpan<float> close,
        PlotStyle? style = null)
    {
        if (x.Length != open.Length || x.Length != high.Length || x.Length != low.Length || x.Length != close.Length)
            throw new ArgumentException("X, Open, High, Low, and Close spans must have identical length.");

        _count = x.Length;
        _x = x.ToArray();
        _open = open.ToArray();
        _high = high.ToArray();
        _low = low.ToArray();
        _close = close.ToArray();
        if (style != null) Style = style;
    }

    public void UpdateData(ReadOnlySpan<OhlcBar> bars)
    {
        EnsureCapacity(bars.Length);
        _count = bars.Length;
        for (int i = 0; i < _count; i++)
        {
            _x[i] = bars[i].X;
            _open[i] = bars[i].Open;
            _high[i] = bars[i].High;
            _low[i] = bars[i].Low;
            _close[i] = bars[i].Close;
        }
        _cachedLimits = AxisLimits.Empty;
        _onChanged?.Invoke();
    }

    public void UpdateData(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> open,
        ReadOnlySpan<float> high,
        ReadOnlySpan<float> low,
        ReadOnlySpan<float> close)
    {
        if (x.Length != open.Length || x.Length != high.Length || x.Length != low.Length || x.Length != close.Length)
            throw new ArgumentException("X, Open, High, Low, and Close spans must have identical length.");

        EnsureCapacity(x.Length);
        _count = x.Length;
        if (_count > 0)
        {
            x.CopyTo(_x);
            open.CopyTo(_open);
            high.CopyTo(_high);
            low.CopyTo(_low);
            close.CopyTo(_close);
        }
        _cachedLimits = AxisLimits.Empty;
        _onChanged?.Invoke();
    }

    private void EnsureCapacity(int required)
    {
        if (_x.Length >= required) return;
        int cap = Math.Max(required, _x.Length * 2);
        _x = new float[cap];
        _open = new float[cap];
        _high = new float[cap];
        _low = new float[cap];
        _close = new float[cap];
    }

    internal float ComputeHalfDataWidth()
    {
        if (TickWidth.HasValue && TickWidth.Value > 0f)
            return TickWidth.Value * 0.5f;
        if (_count < 2) return 0.35f;

        float minStep = float.MaxValue;
        for (int i = 1; i < _count; i++)
        {
            float d = MathF.Abs(_x[i] - _x[i - 1]);
            if (d > 1e-6f && d < minStep) minStep = d;
        }
        if (minStep == float.MaxValue) minStep = 1.0f;
        return minStep * 0.35f;
    }

    public AxisLimits GetLimits()
    {
        if (_cachedLimits.IsValid) return _cachedLimits;
        if (_count == 0)
        {
            _cachedLimits = AxisLimits.Default;
            return _cachedLimits;
        }

        float minX = _x[0], maxX = _x[0];
        float minY = _low[0], maxY = _high[0];
        for (int i = 1; i < _count; i++)
        {
            if (_x[i] < minX) minX = _x[i];
            if (_x[i] > maxX) maxX = _x[i];
            if (_low[i] < minY) minY = _low[i];
            if (_high[i] > maxY) maxY = _high[i];
        }

        float halfW = ComputeHalfDataWidth();
        if (maxY == minY) { minY -= 1f; maxY += 1f; }
        _cachedLimits = new AxisLimits(minX - halfW, maxX + halfW, minY, maxY).WithPadding(0.02, 0.06);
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

        float halfDataW = ComputeHalfDataWidth();
        float bestDist = float.MaxValue;
        int bestIdx = -1;
        float bestPx = 0f, bestPy = 0f;

        for (int i = 0; i < _count; i++)
        {
            float px = converter.GetPixelX(_x[i]);
            float pxL = converter.GetPixelX(_x[i] - halfDataW);
            float pxR = converter.GetPixelX(_x[i] + halfDataW);
            float pyHigh = converter.GetPixelY(_high[i]);
            float pyLow = converter.GetPixelY(_low[i]);
            float top = Math.Min(pyHigh, pyLow);
            float bottom = Math.Max(pyHigh, pyLow);

            float cx = Math.Clamp(pixelX, Math.Min(pxL, pxR), Math.Max(pxL, pxR));
            float cy = Math.Clamp(pixelY, top, bottom);
            float dx = pixelX - cx;
            float dy = pixelY - cy;
            float dist = MathF.Sqrt(dx * dx + dy * dy);
            if (dist <= maxRadiusPixels && dist < bestDist)
            {
                bestDist = dist;
                bestIdx = i;
                bestPx = px;
                bestPy = converter.GetPixelY(_close[i]);
            }
        }

        if (bestIdx < 0) return false;

        result = new HitTestResult(
            this,
            bestIdx,
            _x[bestIdx],
            _close[bestIdx],
            bestPx,
            bestPy,
            bestDist,
            Label);
        return true;
    }

    public void Render(IGraphicsCanvas canvas, CoordinateConverter converter, PlotTheme theme)
    {
        if (_count == 0) return;

        float halfDataW = ComputeHalfDataWidth();
        float halfTickPx = Math.Max(2.0f, MathF.Abs(converter.GetPixelX(halfDataW) - converter.GetPixelX(0.0)));

        _bullPath.Clear();
        _bearPath.Clear();

        for (int i = 0; i < _count; i++)
        {
            float px = converter.GetPixelX(_x[i]);
            float pyOpen = converter.GetPixelY(_open[i]);
            float pyHigh = converter.GetPixelY(_high[i]);
            float pyLow = converter.GetPixelY(_low[i]);
            float pyClose = converter.GetPixelY(_close[i]);

            VectorPath target = _close[i] >= _open[i] ? _bullPath : _bearPath;
            target.AddLine(px, pyHigh, px, pyLow);
            target.AddLine(px - halfTickPx, pyOpen, px, pyOpen);
            target.AddLine(px, pyClose, px + halfTickPx, pyClose);
        }

        float strokeW = Math.Max(1.0f, Style.StrokeWidth);
        if (_bullPath.VerbCount > 0)
            canvas.DrawPath(_bullPath, new Paint(BullishColor, PaintStyle.Stroke, strokeW, StrokeJoin.Miter, StrokeCap.Square));
        if (_bearPath.VerbCount > 0)
            canvas.DrawPath(_bearPath, new Paint(BearishColor, PaintStyle.Stroke, strokeW, StrokeJoin.Miter, StrokeCap.Square));
    }

    public void Dispose()
    {
        _bullPath.Clear();
        _bearPath.Clear();
        _onChanged = null;
    }
}
