namespace Glacier.Plot.Plottables;

using System;
using System.Collections.Generic;
using Glacier.Graphics;
using Glacier.Graphics.Vector;
using Glacier.Plot.Core;

/// <summary>
/// 2D scalar contour plot extracting iso-level curves via Marching Squares
/// with optional underlying colormap field rendering.
/// </summary>
public sealed class ContourPlot : IPlottable, IDisposable
{
    private readonly float[] _data;
    private readonly int _rows;
    private readonly int _cols;
    private readonly float _xMin;
    private readonly float _xMax;
    private readonly float _yMin;
    private readonly float _yMax;
    private readonly float _minVal;
    private readonly float _maxVal;
    private readonly float[] _levels;
    private readonly Rgba32[] _bgPixels;
    private ColorMap _cachedMap;
    private bool _bgPixelsValid;
    private readonly VectorPath _linePath = new();

    public string? Label { get; set; }
    public PlotStyle Style { get; set; } = new() { StrokeWidth = 1.5f };
    public ColorMap Map { get; set; } = ColorMap.Viridis;
    public bool FillBackground { get; set; } = true;
    public bool ShowLines { get; set; } = true;
    public float LineWidth { get; set; } = 1.5f;
    public ReadOnlySpan<float> Levels => _levels;

    public ContourPlot(
        ReadOnlySpan<float> flatData,
        int rows,
        int cols,
        int levelCount = 10,
        ColorMap colormap = ColorMap.Viridis,
        float xMin = 0f,
        float xMax = float.NaN,
        float yMin = 0f,
        float yMax = float.NaN)
        : this(flatData, rows, cols, BuildUniformLevels(flatData, levelCount), colormap, xMin, xMax, yMin, yMax)
    {
    }

    public ContourPlot(
        ReadOnlySpan<float> flatData,
        int rows,
        int cols,
        ReadOnlySpan<float> explicitLevels,
        ColorMap colormap = ColorMap.Viridis,
        float xMin = 0f,
        float xMax = float.NaN,
        float yMin = 0f,
        float yMax = float.NaN)
    {
        if (rows < 2) throw new ArgumentOutOfRangeException(nameof(rows), "ContourPlot requires at least 2 rows.");
        if (cols < 2) throw new ArgumentOutOfRangeException(nameof(cols), "ContourPlot requires at least 2 columns.");
        int expectedLen = checked(rows * cols);
        if (flatData.Length != expectedLen)
            throw new ArgumentException("Data length must equal rows * cols.");

        _rows = rows;
        _cols = cols;
        _data = flatData.ToArray();
        _xMin = xMin;
        _xMax = float.IsNaN(xMax) ? xMin + (cols - 1) : xMax;
        _yMin = yMin;
        _yMax = float.IsNaN(yMax) ? yMin + (rows - 1) : yMax;
        if (_xMax <= _xMin) throw new ArgumentException("xMax must be greater than xMin.");
        if (_yMax <= _yMin) throw new ArgumentException("yMax must be greater than yMin.");

        Map = colormap;
        _levels = explicitLevels.ToArray();
        _bgPixels = new Rgba32[expectedLen];

        var (min, max) = ComputeFiniteMinMax(_data);
        if (max == min) max += 1f;
        _minVal = min;
        _maxVal = max;
    }

    private static (float Min, float Max) ComputeFiniteMinMax(ReadOnlySpan<float> data)
    {
        float min = float.PositiveInfinity;
        float max = float.NegativeInfinity;
        bool found = false;
        for (int i = 0; i < data.Length; i++)
        {
            float v = data[i];
            if (float.IsFinite(v))
            {
                if (v < min) min = v;
                if (v > max) max = v;
                found = true;
            }
        }
        return found ? (min, max) : (0f, 0f);
    }

    private static float[] BuildUniformLevels(ReadOnlySpan<float> flatData, int levelCount)
    {
        if (levelCount <= 0) throw new ArgumentOutOfRangeException(nameof(levelCount));
        if (flatData.IsEmpty) return Array.Empty<float>();

        var (min, max) = ComputeFiniteMinMax(flatData);
        if (max == min) return [min];

        double span = (double)max - (double)min;
        if (!double.IsFinite(span) || span <= 0.0) return [min];

        float[] levels = new float[levelCount];
        for (int i = 0; i < levelCount; i++)
        {
            double t = (i + 1.0) / (levelCount + 1.0);
            levels[i] = (float)(min + t * span);
        }
        return levels;
    }

    public AxisLimits GetLimits() => new(_xMin, _xMax, _yMin, _yMax);

    public void Render(IGraphicsCanvas canvas, CoordinateConverter converter, PlotTheme theme)
    {
        if (_rows < 2 || _cols < 2) return;

        if (FillBackground)
        {
            if (!_bgPixelsValid || _cachedMap != Map)
            {
                PopulateBackgroundPixels();
                _cachedMap = Map;
                _bgPixelsValid = true;
            }

            float pxLeft = converter.GetPixelX(_xMin);
            float pxRight = converter.GetPixelX(_xMax);
            float pyTop = converter.GetPixelY(_yMax);
            float pyBottom = converter.GetPixelY(_yMin);

            var span2d = new ReadOnlySpan2D<Rgba32>(_bgPixels, _cols, _rows, _cols);
            canvas.DrawImage(
                span2d,
                MathF.Min(pxLeft, pxRight),
                MathF.Min(pyTop, pyBottom),
                MathF.Abs(pxRight - pxLeft),
                MathF.Abs(pyBottom - pyTop));
        }

        if (!ShowLines || _levels.Length == 0) return;

        float dx = (_xMax - _xMin) / (_cols - 1);
        float dy = (_yMax - _yMin) / (_rows - 1);
        float range = _maxVal - _minVal;
        float invRange = range > 0f ? 1.0f / range : 1.0f;

        for (int li = 0; li < _levels.Length; li++)
        {
            float level = _levels[li];
            _linePath.Clear();
            ExtractLevelContours(level, dx, dy, converter, _linePath);

            if (_linePath.VerbCount == 0) continue;

            Rgba32 strokeColor = FillBackground
                ? new Rgba32(15, 20, 30, 210)
                : HeatmapPlot.SampleColormap(Math.Clamp((level - _minVal) * invRange, 0f, 1f), Map);

            canvas.DrawPath(_linePath, new Paint(strokeColor, PaintStyle.Stroke, Math.Max(0.75f, LineWidth), StrokeJoin.Round, StrokeCap.Round));
        }
    }

    private void PopulateBackgroundPixels()
    {
        float range = _maxVal - _minVal;
        float invRange = range > 0f ? 1.0f / range : 1.0f;

        for (int r = 0; r < _rows; r++)
        {
            int dataRow = _rows - 1 - r;
            int inBase = dataRow * _cols;
            int outBase = r * _cols;
            for (int c = 0; c < _cols; c++)
            {
                float norm = Math.Clamp((_data[inBase + c] - _minVal) * invRange, 0f, 1f);
                _bgPixels[outBase + c] = HeatmapPlot.SampleColormap(norm, Map);
            }
        }
    }

    private void ExtractLevelContours(float level, float dx, float dy, in CoordinateConverter converter, VectorPath path)
    {
        for (int r = 0; r < _rows - 1; r++)
        {
            float y0 = _yMin + r * dy;
            float y1 = y0 + dy;
            int row0 = r * _cols;
            int row1 = (r + 1) * _cols;

            for (int c = 0; c < _cols - 1; c++)
            {
                float z00 = _data[row0 + c];
                float z10 = _data[row0 + c + 1];
                float z11 = _data[row1 + c + 1];
                float z01 = _data[row1 + c];

                int mask = (z00 >= level ? 1 : 0)
                         | (z10 >= level ? 2 : 0)
                         | (z11 >= level ? 4 : 0)
                         | (z01 >= level ? 8 : 0);

                if (mask == 0 || mask == 15) continue;

                float x0 = _xMin + c * dx;
                float x1 = x0 + dx;

                // Edge 0: bottom (z00 -> z10), Edge 1: right (z10 -> z11), Edge 2: top (z01 -> z11), Edge 3: left (z00 -> z01)
                switch (mask)
                {
                    case 1:
                    case 14:
                        AddEdgeSegment(x0, y0, x1, y0, z00, z10, x0, y0, x0, y1, z00, z01, level, converter, path);
                        break;
                    case 2:
                    case 13:
                        AddEdgeSegment(x0, y0, x1, y0, z00, z10, x1, y0, x1, y1, z10, z11, level, converter, path);
                        break;
                    case 3:
                    case 12:
                        AddEdgeSegment(x0, y0, x0, y1, z00, z01, x1, y0, x1, y1, z10, z11, level, converter, path);
                        break;
                    case 4:
                    case 11:
                        AddEdgeSegment(x1, y0, x1, y1, z10, z11, x0, y1, x1, y1, z01, z11, level, converter, path);
                        break;
                    case 5:
                        {
                            float center = 0.25f * (z00 + z10 + z11 + z01);
                            if (center >= level)
                            {
                                AddEdgeSegment(x0, y0, x1, y0, z00, z10, x1, y0, x1, y1, z10, z11, level, converter, path);
                                AddEdgeSegment(x0, y1, x1, y1, z01, z11, x0, y0, x0, y1, z00, z01, level, converter, path);
                            }
                            else
                            {
                                AddEdgeSegment(x0, y0, x1, y0, z00, z10, x0, y0, x0, y1, z00, z01, level, converter, path);
                                AddEdgeSegment(x1, y0, x1, y1, z10, z11, x0, y1, x1, y1, z01, z11, level, converter, path);
                            }
                        }
                        break;
                    case 6:
                    case 9:
                        AddEdgeSegment(x0, y0, x1, y0, z00, z10, x0, y1, x1, y1, z01, z11, level, converter, path);
                        break;
                    case 7:
                    case 8:
                        AddEdgeSegment(x0, y0, x0, y1, z00, z01, x0, y1, x1, y1, z01, z11, level, converter, path);
                        break;
                    case 10:
                        {
                            float center = 0.25f * (z00 + z10 + z11 + z01);
                            if (center >= level)
                            {
                                AddEdgeSegment(x0, y0, x1, y0, z00, z10, x0, y0, x0, y1, z00, z01, level, converter, path);
                                AddEdgeSegment(x1, y0, x1, y1, z10, z11, x0, y1, x1, y1, z01, z11, level, converter, path);
                            }
                            else
                            {
                                AddEdgeSegment(x0, y0, x1, y0, z00, z10, x1, y0, x1, y1, z10, z11, level, converter, path);
                                AddEdgeSegment(x0, y1, x1, y1, z01, z11, x0, y0, x0, y1, z00, z01, level, converter, path);
                            }
                        }
                        break;
                }
            }
        }
    }

    private static void AddEdgeSegment(
        float ax0, float ay0, float ax1, float ay1, float az0, float az1,
        float bx0, float by0, float bx1, float by1, float bz0, float bz1,
        float level,
        in CoordinateConverter converter,
        VectorPath path)
    {
        float ta = MathF.Abs(az1 - az0) > 1e-7f ? Math.Clamp((level - az0) / (az1 - az0), 0f, 1f) : 0.5f;
        float tb = MathF.Abs(bz1 - bz0) > 1e-7f ? Math.Clamp((level - bz0) / (bz1 - bz0), 0f, 1f) : 0.5f;

        float xA = ax0 + ta * (ax1 - ax0);
        float yA = ay0 + ta * (ay1 - ay0);
        float xB = bx0 + tb * (bx1 - bx0);
        float yB = by0 + tb * (by1 - by0);

        path.AddLine(converter.GetPixelX(xA), converter.GetPixelY(yA), converter.GetPixelX(xB), converter.GetPixelY(yB));
    }

    public void Dispose()
    {
        _linePath.Clear();
    }
}
