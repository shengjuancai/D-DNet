#!/usr/bin/env python
"""Run independent PredNet forecasts from each configured start time."""

from datetime import timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from forecast import run_prednet
from run_config import parse_time, script_config, timestamps


def main():
    config, for_training = script_config(__doc__, danet_training_option=True)
    if for_training:
        start = parse_time(config["start_train_danet"])
        end = parse_time(config["end_train_danet"])
        horizon = timedelta(hours=config.get("danet_training_horizon_hours", 45))
        windows = ((t, min(t + horizon, end)) for t in timestamps(start, end, config["time_interval_start"]))
    else:
        start = parse_time(config["start_test"])
        end = parse_time(config["end_test"])
        horizon = timedelta(hours=config.get("forecast_horizon_hours", 120))
        windows = ((t, t + horizon) for t in timestamps(start, end, config["time_interval_start"]))
    if start > end:
        raise ValueError("The start date must precede or equal the end date.")
    run_prednet(config, windows, config["path_out_5days"])


if __name__ == "__main__":
    main()
