namespace Glacier.Plot.Rendering;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security;
using System.Text;
using Glacier.Graphics;
using Glacier.Graphics.Svg;
using Glacier.Graphics.Text;
using Glacier.Graphics.Vector;
using CoreSvgCanvas = Glacier.Graphics.Svg.SvgGraphicsCanvas;

/// <summary>
/// Pure managed C# vector SVG canvas implementing <see cref="IGraphicsCanvas"/>.
/// Delegates core SVG 1.1/2.0 path, fill, clip, text, and image serialization to
/// <see cref="Glacier.Graphics.Svg.SvgGraphicsCanvas"/> while preserving v1.x
/// <see cref="ToString"/>, <see cref="SaveTo"/>, and rotated Y-axis label support.
/// </summary>
public sealed class SvgGraphicsCanvas : IGraphicsCanvas
{
    private readonly CoreSvgCanvas _inner;
    private readonly List<string> _rotatedElements = new();

    public int Width { get; }
    public int Height { get; }
    public CoreSvgCanvas InnerCanvas => _inner;

    public SvgGraphicsCanvas(int width, int height, SvgExportOptions? options = null)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));

        Width = width;
        Height = height;
        _inner = new CoreSvgCanvas(width, height, options ?? new SvgExportOptions(IncludeXmlDeclaration: false, OutlineText: false, PrettyPrint: true));
    }

    public void Clear(Rgba32 color) => _inner.Clear(color);

    public void DrawPath(in VectorPath path, in Paint paint) => _inner.DrawPath(in path, in paint);

    public void FillPath(in VectorPath path, in Paint paint) => _inner.FillPath(in path, in paint);

    public void DrawText(ReadOnlySpan<char> text, float x, float y, in Font font, in Paint paint)
        => _inner.DrawText(text, x, y, in font, in paint);

    internal void DrawTextRotated(ReadOnlySpan<char> text, float x, float y, float angleDegrees, in Font font, in Paint paint)
    {
        if (text.IsEmpty || paint.Color.A == 0) return;

        string escaped = SecurityElement.Escape(text.ToString()) ?? string.Empty;
        string escapedFamily = SecurityElement.Escape(font.FamilyName) ?? "Sans-Serif";
        string fontWeight = font.Bold ? "font-weight=\"bold\" " : string.Empty;
        string fontStyle = font.Italic ? "font-style=\"italic\" " : string.Empty;
        string fill = FormatColor(paint.Color);
        string opacityAttr = paint.Color.A < 255
            ? string.Create(CultureInfo.InvariantCulture, $" fill-opacity=\"{paint.Color.A / 255.0f:0.###}\"")
            : string.Empty;

        string element = string.Create(
            CultureInfo.InvariantCulture,
            $"  <text x=\"{x:0.##}\" y=\"{y:0.##}\" text-anchor=\"middle\" transform=\"rotate({angleDegrees:0.##} {x:0.##} {y:0.##})\" font-family=\"{escapedFamily}\" font-size=\"{font.Size:0.##}\" {fontWeight}{fontStyle}fill=\"{fill}\"{opacityAttr}>{escaped}</text>");
        _rotatedElements.Add(element);
    }

    public void DrawImage(in ReadOnlySpan2D<Rgba32> image, float x, float y, float width, float height)
        => _inner.DrawImage(in image, x, y, width, height);

    public void Save() => _inner.Save();

    public void Restore() => _inner.Restore();

    public void ClipPath(in VectorPath path) => _inner.ClipPath(in path);

    public void Flush() => _inner.Flush();

    public void Dispose() => _inner.Dispose();

    public string ToSvgString()
    {
        string baseSvg = _inner.ToSvgString();
        if (_rotatedElements.Count == 0)
            return baseSvg;

        int closeIdx = baseSvg.LastIndexOf("</svg>", StringComparison.Ordinal);
        if (closeIdx < 0)
            return baseSvg;

        var sb = new StringBuilder(baseSvg.Length + _rotatedElements.Count * 128);
        sb.Append(baseSvg, 0, closeIdx);
        for (int i = 0; i < _rotatedElements.Count; i++)
        {
            sb.AppendLine(_rotatedElements[i]);
        }
        sb.Append(baseSvg, closeIdx, baseSvg.Length - closeIdx);
        return sb.ToString();
    }

    public override string ToString() => ToSvgString();

    public void SaveTo(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var writer = new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false), leaveOpen: true);
        writer.Write(ToSvgString());
        writer.Flush();
    }

    private static string FormatColor(Rgba32 c)
        => string.Create(CultureInfo.InvariantCulture, $"#{c.R:X2}{c.G:X2}{c.B:X2}");
}
