namespace Glacier.Plot.Plottables;

using System;
using System.Buffers;
using System.Numerics;
using Glacier.Graphics;
using Glacier.Graphics.Vector;
using Glacier.Plot.Core;

/// <summary>
/// Software 3D surface mesh plottable with camera azimuth/elevation rotation,
/// back-to-front painter's algorithm sorting, Lambertian shading, and optional wireframe edges.
/// </summary>
public sealed class Surface3DPlot : IPlottable, IDisposable
{
    private readonly float[] _zData;
    private readonly int _rows;
    private readonly int _cols;
    private readonly float _xMin;
    private readonly float _xMax;
    private readonly float _yMin;
    private readonly float _yMax;
    private readonly float _zMin;
    private readonly float _zMax;
    private readonly VectorPath _quadPath = new();
    private readonly VectorPath _boxPath = new();

    public string? Label { get; set; }
    public PlotStyle Style { get; set; } = new() { StrokeWidth = 0.8f };
    public ColorMap Map { get; set; } = ColorMap.Viridis;
    public float AzimuthDegrees { get; set; } = -40f;
    public float ElevationDegrees { get; set; } = 30f;
    public float Zoom { get; set; } = 1.0f;
    public bool ShowWireframe { get; set; } = true;
    public bool ShowAxesBox { get; set; } = true;
    public bool EnableShading { get; set; } = true;
    public Rgba32 WireframeColor { get; set; } = new(20, 24, 34, 150);

    public Surface3DPlot(
        ReadOnlySpan<float> flatZ,
        int rows,
        int cols,
        ColorMap colormap = ColorMap.Viridis,
        float xMin = 0f,
        float xMax = float.NaN,
        float yMin = 0f,
        float yMax = float.NaN)
    {
        if (rows < 2) throw new ArgumentOutOfRangeException(nameof(rows), "Surface3DPlot requires at least 2 rows.");
        if (cols < 2) throw new ArgumentOutOfRangeException(nameof(cols), "Surface3DPlot requires at least 2 columns.");
        int expectedLen = checked(rows * cols);
        if (flatZ.Length != expectedLen)
            throw new ArgumentException("Z data length must equal rows * cols.");

        _rows = rows;
        _cols = cols;
        _zData = flatZ.ToArray();
        Map = colormap;
        _xMin = xMin;
        _xMax = float.IsNaN(xMax) ? xMin + (cols - 1) : xMax;
        _yMin = yMin;
        _yMax = float.IsNaN(yMax) ? yMin + (rows - 1) : yMax;

        float min = _zData[0], max = _zData[0];
        for (int i = 1; i < _zData.Length; i++)
        {
            if (_zData[i] < min) min = _zData[i];
            if (_zData[i] > max) max = _zData[i];
        }
        if (max == min) max += 1f;
        _zMin = min;
        _zMax = max;
    }

    public AxisLimits GetLimits() => new(-1.2, 1.2, -1.2, 1.2);

    public void Render(IGraphicsCanvas canvas, CoordinateConverter converter, PlotTheme theme)
    {
        if (_rows < 2 || _cols < 2) return;

        float azRad = AzimuthDegrees * (MathF.PI / 180f);
        float elRad = ElevationDegrees * (MathF.PI / 180f);

        float cosAz = MathF.Cos(azRad), sinAz = MathF.Sin(azRad);
        float cosEl = MathF.Cos(elRad), sinEl = MathF.Sin(elRad);

        float centerX = converter.Dimensions.DataLeft + converter.Dimensions.DataWidth * 0.5f;
        float centerY = converter.Dimensions.DataTop + converter.Dimensions.DataHeight * 0.5f;
        float scale = MathF.Min(converter.Dimensions.DataWidth, converter.Dimensions.DataHeight) * 0.36f * MathF.Max(0.1f, Zoom);

        if (ShowAxesBox)
        {
            DrawAxesBox(canvas, theme.AxisColor, cosAz, sinAz, cosEl, sinEl, centerX, centerY, scale);
        }

        int vertexCount = _rows * _cols;
        Vector3[] viewVerts = ArrayPool<Vector3>.Shared.Rent(vertexCount);
        float[] pxVerts = ArrayPool<float>.Shared.Rent(vertexCount);
        float[] pyVerts = ArrayPool<float>.Shared.Rent(vertexCount);

        int quadCount = (_rows - 1) * (_cols - 1);
        int[] quadIndices = ArrayPool<int>.Shared.Rent(quadCount);
        float[] quadDepths = ArrayPool<float>.Shared.Rent(quadCount);

        try
        {
            float zRange = _zMax - _zMin;
            float invZRange = zRange > 0f ? 1.0f / zRange : 1.0f;

            for (int r = 0; r < _rows; r++)
            {
                float ny = -1f + 2f * r / (_rows - 1);
                int rowOffset = r * _cols;
                for (int c = 0; c < _cols; c++)
                {
                    float nx = -1f + 2f * c / (_cols - 1);
                    float nz = -1f + 2f * (_zData[rowOffset + c] - _zMin) * invZRange;

                    var v = RotatePoint(nx, ny, nz, cosAz, sinAz, cosEl, sinEl);
                    int idx = rowOffset + c;
                    viewVerts[idx] = v;
                    pxVerts[idx] = centerX + v.X * scale;
                    pyVerts[idx] = centerY - v.Y * scale;
                }
            }

            int q = 0;
            for (int r = 0; r < _rows - 1; r++)
            {
                for (int c = 0; c < _cols - 1; c++)
                {
                    int i00 = r * _cols + c;
                    int i10 = i00 + 1;
                    int i11 = i00 + _cols + 1;
                    int i01 = i00 + _cols;
                    quadIndices[q] = q;
                    quadDepths[q] = 0.25f * (viewVerts[i00].Z + viewVerts[i10].Z + viewVerts[i11].Z + viewVerts[i01].Z);
                    q++;
                }
            }

            Array.Sort(quadDepths, quadIndices, 0, quadCount);

            var lightDir = Vector3.Normalize(new Vector3(0.45f, 0.55f, 0.70f));
            int quadCols = _cols - 1;
            var wirePaint = new Paint(WireframeColor, PaintStyle.Stroke, MathF.Max(0.5f, Style.StrokeWidth));

            for (int qi = 0; qi < quadCount; qi++)
            {
                int rawQuad = quadIndices[qi];
                int r = rawQuad / quadCols;
                int c = rawQuad - r * quadCols;

                int i00 = r * _cols + c;
                int i10 = i00 + 1;
                int i11 = i00 + _cols + 1;
                int i01 = i00 + _cols;

                float avgZ = 0.25f * (_zData[i00] + _zData[i10] + _zData[i11] + _zData[i01]);
                float t = Math.Clamp((avgZ - _zMin) * invZRange, 0f, 1f);
                Rgba32 baseColor = HeatmapPlot.SampleColormap(t, Map);

                if (EnableShading)
                {
                    var e1 = viewVerts[i10] - viewVerts[i00];
                    var e2 = viewVerts[i01] - viewVerts[i00];
                    var normal = Vector3.Cross(e1, e2);
                    float len = normal.Length();
                    float shade = 0.85f;
                    if (len > 1e-6f)
                    {
                        normal /= len;
                        float ndotl = MathF.Abs(Vector3.Dot(normal, lightDir));
                        shade = 0.35f + 0.65f * ndotl;
                    }
                    baseColor = new Rgba32(
                        (byte)Math.Clamp(baseColor.R * shade, 0f, 255f),
                        (byte)Math.Clamp(baseColor.G * shade, 0f, 255f),
                        (byte)Math.Clamp(baseColor.B * shade, 0f, 255f),
                        baseColor.A);
                }

                _quadPath.Clear();
                _quadPath.MoveTo(pxVerts[i00], pyVerts[i00]);
                _quadPath.LineTo(pxVerts[i10], pyVerts[i10]);
                _quadPath.LineTo(pxVerts[i11], pyVerts[i11]);
                _quadPath.LineTo(pxVerts[i01], pyVerts[i01]);
                _quadPath.Close();

                canvas.FillPath(_quadPath, new Paint(baseColor, PaintStyle.Fill));
                if (ShowWireframe)
                {
                    canvas.DrawPath(_quadPath, wirePaint);
                }
            }
        }
        finally
        {
            ArrayPool<Vector3>.Shared.Return(viewVerts);
            ArrayPool<float>.Shared.Return(pxVerts);
            ArrayPool<float>.Shared.Return(pyVerts);
            ArrayPool<int>.Shared.Return(quadIndices);
            ArrayPool<float>.Shared.Return(quadDepths);
        }
    }

    private void DrawAxesBox(
        IGraphicsCanvas canvas,
        Rgba32 axisColor,
        float cosAz,
        float sinAz,
        float cosEl,
        float sinEl,
        float centerX,
        float centerY,
        float scale)
    {
        Span<Vector3> corners = stackalloc Vector3[8];
        Span<float> px = stackalloc float[8];
        Span<float> py = stackalloc float[8];
        int idx = 0;
        for (int z = -1; z <= 1; z += 2)
        {
            for (int y = -1; y <= 1; y += 2)
            {
                for (int x = -1; x <= 1; x += 2)
                {
                    var v = RotatePoint(x, y, z, cosAz, sinAz, cosEl, sinEl);
                    corners[idx] = v;
                    px[idx] = centerX + v.X * scale;
                    py[idx] = centerY - v.Y * scale;
                    idx++;
                }
            }
        }

        _boxPath.Clear();
        ReadOnlySpan<int> edges =
        [
            0, 1, 1, 3, 3, 2, 2, 0,
            4, 5, 5, 7, 7, 6, 6, 4,
            0, 4, 1, 5, 2, 6, 3, 7
        ];
        for (int e = 0; e < edges.Length; e += 2)
        {
            int a = edges[e];
            int b = edges[e + 1];
            _boxPath.AddLine(px[a], py[a], px[b], py[b]);
        }

        canvas.DrawPath(_boxPath, new Paint(axisColor.WithAlpha(130), PaintStyle.Stroke, 1.0f));
    }

    private static Vector3 RotatePoint(float x, float y, float z, float cosAz, float sinAz, float cosEl, float sinEl)
    {
        // Rotate around Z (azimuth), then tilt around X (elevation) so Z points up on screen
        float xr = x * cosAz - y * sinAz;
        float yr = x * sinAz + y * cosAz;
        float zr = z;

        float screenX = xr;
        float screenY = yr * sinEl + zr * cosEl;
        float depthZ = -yr * cosEl + zr * sinEl;
        return new Vector3(screenX, screenY, depthZ);
    }

    public void Dispose()
    {
        _quadPath.Clear();
        _boxPath.Clear();
    }
}
