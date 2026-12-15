namespace Glacier.Plot.Core;

using System;

/// <summary>
/// Configuration and limits for a single coordinate axis.
/// </summary>
public sealed class Axis
{
    private string? _label;
    private double _min = 0.0;
    private double _max = 10.0;
    private bool _autoScale = true;
    private bool _showGrid = true;
    private bool _showTicks = true;
    private Action? _onChanged;

    internal void AttachChangeHandler(Action onChanged) => _onChanged = onChanged;

    private void NotifyChanged() => _onChanged?.Invoke();

    public string? Label
    {
        get => _label;
        set
        {
            if (_label != value)
            {
                _label = value;
                NotifyChanged();
            }
        }
    }

    public double Min
    {
        get => _min;
        set
        {
            if (!_min.Equals(value))
            {
                _min = value;
                NotifyChanged();
            }
        }
    }

    public double Max
    {
        get => _max;
        set
        {
            if (!_max.Equals(value))
            {
                _max = value;
                NotifyChanged();
            }
        }
    }

    public bool AutoScale
    {
        get => _autoScale;
        set
        {
            if (_autoScale != value)
            {
                _autoScale = value;
                NotifyChanged();
            }
        }
    }

    public bool ShowGrid
    {
        get => _showGrid;
        set
        {
            if (_showGrid != value)
            {
                _showGrid = value;
                NotifyChanged();
            }
        }
    }

    public bool ShowTicks
    {
        get => _showTicks;
        set
        {
            if (_showTicks != value)
            {
                _showTicks = value;
                NotifyChanged();
            }
        }
    }

    public void SetLimits(double min, double max)
    {
        if (double.IsNaN(min) || double.IsNaN(max) || min >= max) return;
        _min = min;
        _max = max;
        _autoScale = false;
        NotifyChanged();
    }

    public void Zoom(double factor, double centerFraction = 0.5)
    {
        if (factor <= 0 || double.IsNaN(factor) || double.IsInfinity(factor)) return;
        double span = _max - _min;
        if (span <= 0) return;
        double newSpan = span / factor;
        double center = _min + span * centerFraction;
        _min = center - newSpan * centerFraction;
        _max = _min + newSpan;
        _autoScale = false;
        NotifyChanged();
    }

    public void Pan(double deltaUnits)
    {
        if (double.IsNaN(deltaUnits) || double.IsInfinity(deltaUnits)) return;
        _min += deltaUnits;
        _max += deltaUnits;
        _autoScale = false;
        NotifyChanged();
    }
}
