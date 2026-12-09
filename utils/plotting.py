"""Spatial forecast scores used by the evaluation notebooks."""

from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_config import parse_time, timestamps


def available_da_starts(config):
    start = parse_time(config["start_test"])
    end = parse_time(config["end_test"]) - timedelta(hours=config.get("forecast_horizon_hours", 120))
    starts = [t for t in timestamps(start, end, config["time_interval_start"])
              if Path(config["path_out_da"].format(t.strftime("%Y%m%d%H"))).is_dir()]
    if not starts:
        raise FileNotFoundError("Run DANet/DANet_testing.py for this configuration first.")
    return starts


def spatial_scores(reference, forecast):
    """Return RMSE and Pearson r over grid cells with paired finite values."""
    valid = np.isfinite(reference) & np.isfinite(forecast)
    if not valid.any():
        return np.nan, np.nan
    observed = reference[valid].astype(np.float64)
    predicted = forecast[valid].astype(np.float64)
    rmse = np.sqrt(np.mean((predicted - observed) ** 2))
    if observed.size < 2 or np.ptp(observed) == 0 or np.ptp(predicted) == 0:
        return rmse, np.nan
    return rmse, np.corrcoef(observed, predicted)[0, 1]


def lead_scores(config, starts, templates, channels):
    """Collect case-by-case RMSE and r for each lead, model and channel."""
    leads = range(0, config.get("forecast_horizon_hours", 120) + 1, config["time_interval"])
    scores = {name: np.empty((len(starts), len(leads), len(channels), 2)) for name in templates}
    for i, start in enumerate(starts):
        init = start.strftime("%Y%m%d%H")
        for j, hours in enumerate(leads):
            stamp = (start + timedelta(hours=hours)).strftime("%Y%m%d%H")
            reference = np.load(config["path_refer"].format(stamp))
            for name, template in templates.items():
                forecast = np.load(template.format(init, stamp))
                for k, channel in enumerate(channels):
                    field = forecast if forecast.ndim == 2 else forecast[..., channel]
                    scores[name][i, j, k] = spatial_scores(reference[..., channel], field)
    return leads, scores


def plot_lead_scores(leads, scores, channels, *, squared_correlation):
    fig, axes = plt.subplots(2, len(channels), figsize=(5 * len(channels), 5),
                             sharex=True, squeeze=False, layout="constrained")
    for col, channel in enumerate(channels):
        for name, values in scores.items():
            rmse = values[:, :, col, 0] * (1e9 if channel == 0 else 1)
            r = values[:, :, col, 1]
            for ax, metric in zip(axes[:, col], (rmse, r ** 2 if squared_correlation else r)):
                mean, spread = np.nanmean(metric, axis=0), np.nanstd(metric, axis=0)
                ax.plot(leads, mean, label=name)
                ax.fill_between(leads, mean - spread, mean + spread, alpha=0.2)
        axes[0, col].set_title(("PM2.5", "AOD550")[channel])
        axes[0, col].set_ylabel(("RMSE (µg/m³)", "RMSE")[channel])
        axes[1, col].set_ylabel("Pearson r²" if squared_correlation else "Pearson r")
        axes[1, col].set_xlabel("Forecast lead (hours)")
    axes[0, 0].legend()
    return fig


def forecast_maps(config, valid, templates):
    """Show reference fields, forecasts and signed errors for one valid time."""
    stamp = valid.strftime("%Y%m%d%H")
    with np.load(config["path_eac4_loc"]) as grid:
        lon, lat = grid["lon"], grid["lat"]
    reference = np.load(config["path_refer"].format(stamp))
    forecasts = {name: np.load(template.format(stamp)) for name, template in templates.items()}
    fig, axes = plt.subplots(4, 1 + len(forecasts), figsize=(3.5 * (1 + len(forecasts)), 9),
                             sharex=True, sharey=True, layout="constrained")
    for channel, (variable, scale, units, maximum) in enumerate(
        (("PM2.5", 1e9, "µg/m³", 150), ("AOD550", 1, "1", 1))
    ):
        row = channel * 2
        observed = reference[..., channel] * scale
        axes[row, 0].pcolormesh(lon, lat, observed, shading="auto", cmap="YlOrRd", vmin=0, vmax=maximum)
        axes[row, 0].set_title(f"EAC4 · {variable}")
        axes[row, 0].set_ylabel("Latitude")
        axes[row + 1, 0].set_visible(False)
        for col, (name, values) in enumerate(forecasts.items(), start=1):
            field = values[..., channel] * scale
            image = axes[row, col].pcolormesh(lon, lat, field, shading="auto", cmap="YlOrRd",
                                              vmin=0, vmax=maximum)
            axes[row, col].set_title(f"{name} · {variable}")
            error = axes[row + 1, col].pcolormesh(lon, lat, field - observed, shading="auto",
                                                  cmap="coolwarm", vmin=-maximum / 2, vmax=maximum / 2)
            rmse, r = spatial_scores(observed, field)
            axes[row + 1, col].set_title(f"RMSE {rmse:.3g} · Pearson r² {r ** 2:.2f}")
            axes[row + 1, col].set_xlabel("Longitude")
        fig.colorbar(image, ax=axes[row], label=units)
        fig.colorbar(error, ax=axes[row + 1, 1:], label=f"Forecast error ({units})")
    fig.suptitle(f"{valid:%Y-%m-%d %H:%M} UTC")
    return fig
