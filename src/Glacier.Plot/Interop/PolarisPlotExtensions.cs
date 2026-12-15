namespace Glacier.Plot.Interop;

using System;
using Glacier.Graphics;
using Glacier.Plot.Figures;
using Glacier.Plot.Plottables;
using Glacier.Polaris;
using Glacier.Polaris.Data;

/// <summary>
/// Zero-copy plotting extensions for Glacier.Polaris DataFrames and Series.
/// </summary>
public static class PolarisPlotExtensions
{
    /// <summary>
    /// Extracts a float array from an ISeries. When possible, prefer <see cref="AsFloatMemory"/> for zero-copy <see cref="Float32Series"/> access.
    /// </summary>
    public static float[] ToFloatArray(this ISeries series)
    {
        if (series is Float32Series f32)
        {
            return f32.Memory.ToArray();
        }

        float[] arr = new float[series.Length];
        if (series is Float64Series f64)
        {
            var span = f64.Memory.Span;
            for (int i = 0; i < span.Length; i++) arr[i] = (float)span[i];
        }
        else if (series is Int32Series i32)
        {
            var span = i32.Memory.Span;
            for (int i = 0; i < span.Length; i++) arr[i] = span[i];
        }
        else
        {
            for (int i = 0; i < series.Length; i++)
            {
                object? obj = series.Get(i);
                arr[i] = obj != null ? Convert.ToSingle(obj) : 0f;
            }
        }
        return arr;
    }

    /// <summary>
    /// Returns a ReadOnlyMemory&lt;float&gt; from an ISeries with zero-copy when the underlying series is Float32Series.
    /// </summary>
    public static ReadOnlyMemory<float> AsFloatMemory(this ISeries series)
    {
        if (series is Float32Series f32)
        {
            return f32.Memory;
        }
        return ToFloatArray(series);
    }

    public static SignalPlot PlotLine(this Figure fig, ISeries xSeries, ISeries ySeries, string? label = null, Rgba32? color = null)
    {
        var x = xSeries.AsFloatMemory();
        var y = ySeries.AsFloatMemory();
        return fig.PlotLine(x, y, label ?? ySeries.Name, color);
    }

    public static ScatterPlot PlotScatter(this Figure fig, ISeries xSeries, ISeries ySeries, string? label = null, Rgba32? color = null)
    {
        var x = xSeries.AsFloatMemory();
        var y = ySeries.AsFloatMemory();
        return fig.PlotScatter(x, y, label ?? ySeries.Name, color);
    }

    public static HistogramPlot PlotHistogram(this Figure fig, ISeries series, int bins = 30, string? label = null, Rgba32? color = null)
    {
        if (series is Float32Series f32)
        {
            return fig.PlotHistogram(f32.Memory.Span, bins, label ?? series.Name, color);
        }

        float[] vals = series.ToFloatArray();
        return fig.PlotHistogram(vals, bins, label ?? series.Name, color);
    }

    public static Figure PlotLine(this DataFrame df, string xColumn, string yColumn, string? title = null)
    {
        var fig = new Figure { Title = title ?? $"{yColumn} vs {xColumn}" };
        fig.XAxis.Label = xColumn;
        fig.YAxis.Label = yColumn;
        fig.PlotLine(df.GetColumn(xColumn), df.GetColumn(yColumn), yColumn);
        return fig;
    }

    public static Figure PlotScatter(this DataFrame df, string xColumn, string yColumn, string? title = null)
    {
        var fig = new Figure { Title = title ?? $"{yColumn} vs {xColumn}" };
        fig.XAxis.Label = xColumn;
        fig.YAxis.Label = yColumn;
        fig.PlotScatter(df.GetColumn(xColumn), df.GetColumn(yColumn), yColumn);
        return fig;
    }

    public static Figure PlotHistogram(this DataFrame df, string column, int bins = 30, string? title = null)
    {
        var fig = new Figure { Title = title ?? $"Distribution of {column}" };
        fig.XAxis.Label = column;
        fig.YAxis.Label = "Count";
        fig.PlotHistogram(df.GetColumn(column), bins, column);
        return fig;
    }

    public static CandlestickPlot PlotCandlestick(
        this Figure fig,
        ISeries xSeries,
        ISeries openSeries,
        ISeries highSeries,
        ISeries lowSeries,
        ISeries closeSeries,
        string? label = null)
    {
        return fig.PlotCandlestick(
            xSeries.AsFloatMemory().Span,
            openSeries.AsFloatMemory().Span,
            highSeries.AsFloatMemory().Span,
            lowSeries.AsFloatMemory().Span,
            closeSeries.AsFloatMemory().Span,
            label ?? closeSeries.Name);
    }

    public static OhlcPlot PlotOhlc(
        this Figure fig,
        ISeries xSeries,
        ISeries openSeries,
        ISeries highSeries,
        ISeries lowSeries,
        ISeries closeSeries,
        string? label = null)
    {
        return fig.PlotOhlc(
            xSeries.AsFloatMemory().Span,
            openSeries.AsFloatMemory().Span,
            highSeries.AsFloatMemory().Span,
            lowSeries.AsFloatMemory().Span,
            closeSeries.AsFloatMemory().Span,
            label ?? closeSeries.Name);
    }

    public static Figure PlotCandlestick(
        this DataFrame df,
        string xColumn,
        string openColumn,
        string highColumn,
        string lowColumn,
        string closeColumn,
        string? title = null)
    {
        var fig = new Figure { Title = title ?? "Candlestick Chart" };
        fig.XAxis.Label = xColumn;
        fig.YAxis.Label = closeColumn;
        fig.PlotCandlestick(
            df.GetColumn(xColumn),
            df.GetColumn(openColumn),
            df.GetColumn(highColumn),
            df.GetColumn(lowColumn),
            df.GetColumn(closeColumn),
            closeColumn);
        return fig;
    }

    public static Figure PlotOhlc(
        this DataFrame df,
        string xColumn,
        string openColumn,
        string highColumn,
        string lowColumn,
        string closeColumn,
        string? title = null)
    {
        var fig = new Figure { Title = title ?? "OHLC Chart" };
        fig.XAxis.Label = xColumn;
        fig.YAxis.Label = closeColumn;
        fig.PlotOhlc(
            df.GetColumn(xColumn),
            df.GetColumn(openColumn),
            df.GetColumn(highColumn),
            df.GetColumn(lowColumn),
            df.GetColumn(closeColumn),
            closeColumn);
        return fig;
    }
}
