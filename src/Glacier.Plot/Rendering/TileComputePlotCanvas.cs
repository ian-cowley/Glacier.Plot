namespace Glacier.Plot.Rendering;

using System;
using System.Collections.Generic;
using Glacier.Graphics;
using Glacier.Graphics.Compute;
using Glacier.Graphics.Raster;
using Glacier.Graphics.Text;
using Glacier.Graphics.Vector;

/// <summary>
/// <see cref="IGraphicsCanvas"/> adapter that records vector geometry into a
/// <see cref="Glacier.Graphics.Compute.VectorCommandBuffer"/> and executes it via
/// <see cref="GpuTileComputeRasterizer"/> against an <see cref="IGpuVectorRasterizerBackend"/>.
/// </summary>
public sealed class TileComputePlotCanvas : IGraphicsCanvas
{
    private readonly LinearFramebuffer _framebuffer;
    private readonly VectorCommandBuffer _commandBuffer = new();
    private readonly GpuTileComputeRasterizer _rasterizer;
    private readonly Stack<RectF?> _clipStack = new();
    private RectF? _currentClip;
    private CpuGraphicsCanvas? _overlayCanvas;
    private bool _disposed;

    public int Width => _framebuffer.Width;
    public int Height => _framebuffer.Height;
    public bool IsHardwareAccelerated => _rasterizer.IsHardwareAccelerated;
    public string BackendName => _rasterizer.Backend.BackendName;
    public VectorCommandBuffer CommandBuffer => _commandBuffer;

    public TileComputePlotCanvas(LinearFramebuffer framebuffer, IGpuVectorRasterizerBackend? backend = null)
    {
        _framebuffer = framebuffer ?? throw new ArgumentNullException(nameof(framebuffer));
        _rasterizer = backend != null
            ? new GpuTileComputeRasterizer(backend)
            : new GpuTileComputeRasterizer();
    }

    public void Clear(Rgba32 color)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _commandBuffer.RecordClear(color);
    }

    public void DrawPath(in VectorPath path, in Paint paint)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (path == null || path.VerbCount == 0 || paint.Color.A == 0) return;

        if (paint.Style == PaintStyle.Fill)
        {
            _commandBuffer.RecordFillPath(path, paint.Color, path.FillRule, _currentClip);
            return;
        }

        if (paint.Style == PaintStyle.StrokeAndFill)
        {
            _commandBuffer.RecordFillPath(path, paint.Color, path.FillRule, _currentClip);
        }

        _commandBuffer.RecordStrokePath(path, in paint, _currentClip);
    }

    public void FillPath(in VectorPath path, in Paint paint)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (path == null || path.VerbCount == 0 || paint.Color.A == 0) return;
        _commandBuffer.RecordFillPath(path, paint.Color, path.FillRule, _currentClip);
    }

    public void DrawText(ReadOnlySpan<char> text, float x, float y, in Font font, in Paint paint)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (text.IsEmpty || paint.Color.A == 0) return;

        FlushVectorCommands();
        var overlay = GetOrCreateOverlayCanvas();
        if (_currentClip.HasValue)
        {
            overlay.Save();
            var clipPath = new VectorPath();
            clipPath.AddRect(_currentClip.Value.Left, _currentClip.Value.Top, _currentClip.Value.Width, _currentClip.Value.Height);
            overlay.ClipPath(clipPath);
            overlay.DrawText(text, x, y, in font, in paint);
            overlay.Restore();
        }
        else
        {
            overlay.DrawText(text, x, y, in font, in paint);
        }
    }

    public void DrawImage(in ReadOnlySpan2D<Rgba32> image, float x, float y, float width, float height)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (image.Width <= 0 || image.Height <= 0 || width <= 0f || height <= 0f) return;

        FlushVectorCommands();
        var overlay = GetOrCreateOverlayCanvas();
        if (_currentClip.HasValue)
        {
            overlay.Save();
            var clipPath = new VectorPath();
            clipPath.AddRect(_currentClip.Value.Left, _currentClip.Value.Top, _currentClip.Value.Width, _currentClip.Value.Height);
            overlay.ClipPath(clipPath);
            overlay.DrawImage(in image, x, y, width, height);
            overlay.Restore();
        }
        else
        {
            overlay.DrawImage(in image, x, y, width, height);
        }
    }

    public void Save()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _clipStack.Push(_currentClip);
    }

    public void Restore()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _currentClip = _clipStack.Count > 0 ? _clipStack.Pop() : null;
    }

    public void ClipPath(in VectorPath path)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (path == null || path.PointCount == 0) return;

        var pts = path.Points;
        float minX = pts[0].X, maxX = pts[0].X;
        float minY = pts[0].Y, maxY = pts[0].Y;
        for (int i = 1; i < pts.Length; i++)
        {
            float px = pts[i].X;
            float py = pts[i].Y;
            if (px < minX) minX = px;
            if (px > maxX) maxX = px;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
        }

        var rect = RectF.FromLTRB(minX, minY, maxX, maxY);
        if (_currentClip.HasValue)
        {
            var c = _currentClip.Value;
            rect = RectF.FromLTRB(
                MathF.Max(c.Left, rect.Left),
                MathF.Max(c.Top, rect.Top),
                MathF.Min(c.Right, rect.Right),
                MathF.Min(c.Bottom, rect.Bottom));
        }

        _currentClip = rect;
    }

    public void Flush()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        FlushVectorCommands();
        _overlayCanvas?.Flush();
    }

    private void FlushVectorCommands()
    {
        if (_commandBuffer.CommandCount > 0)
        {
            _rasterizer.Execute(_commandBuffer, _framebuffer);
            _commandBuffer.Clear();
        }
    }

    private CpuGraphicsCanvas GetOrCreateOverlayCanvas()
        => _overlayCanvas ??= new CpuGraphicsCanvas(_framebuffer);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _overlayCanvas?.Dispose();
        _overlayCanvas = null;
        _commandBuffer.Clear();
    }
}
