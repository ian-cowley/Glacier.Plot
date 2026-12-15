namespace Glacier.Plot.Interop;

using System;
using System.IO;
using Glacier.Graphics;
using Glacier.Graphics.Codecs.Jpeg;
using Glacier.Graphics.Codecs.Webp;
using Glacier.Graphics.Compute;
using Glacier.Graphics.Raster;
using Glacier.Plot.Figures;

/// <summary>
/// Hardware-accelerated 2D rasterization and multi-format export extensions for Glacier.Plot
/// using the first-party Glacier.Graphics engine.
/// </summary>
public static class GlacierGraphicsPlotExtensions
{
    public static LinearFramebuffer RenderToFramebuffer(this Figure figure, int width = 1280, int height = 720)
        => figure.RenderToFramebuffer(width, height);

    public static LinearFramebuffer RenderWithTileCompute(
        this Figure figure,
        int width = 1280,
        int height = 720,
        IGpuVectorRasterizerBackend? backend = null)
        => figure.RenderWithTileCompute(width, height, backend);

    public static byte[] RenderGlacierPng(this Figure figure, int width = 1280, int height = 720)
        => figure.RenderGlacierPng(width, height);

    public static void SaveGlacierPng(this Figure figure, string filePath, int width = 1280, int height = 720)
        => figure.SavePng(filePath, width, height);

    public static byte[] RenderGlacierJpeg(
        this Figure figure,
        int width = 1280,
        int height = 720,
        int quality = 90,
        JpegSubsampling subsampling = JpegSubsampling.YCbCr420)
        => figure.RenderGlacierJpeg(width, height, quality, subsampling);

    public static void SaveGlacierJpeg(
        this Figure figure,
        string filePath,
        int width = 1280,
        int height = 720,
        int quality = 90,
        JpegSubsampling subsampling = JpegSubsampling.YCbCr420)
        => figure.SaveJpeg(filePath, width, height, quality, subsampling);

    public static byte[] RenderGlacierWebp(this Figure figure, int width = 1280, int height = 720, WebpEncodeOptions? options = null)
        => figure.RenderGlacierWebp(width, height, options);

    public static void SaveGlacierWebp(this Figure figure, string filePath, int width = 1280, int height = 720, WebpEncodeOptions? options = null)
        => figure.SaveWebp(filePath, width, height, options);

    public static void RenderToGlacierCanvas(this Figure figure, IGraphicsCanvas canvas, int width, int height)
        => figure.Render(canvas, width, height);
}
