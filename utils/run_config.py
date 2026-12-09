"""Configuration shared by the command-line entry points."""

import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = {"trained_prednet", "trained_danet", "prednet_training_save",
             "danet_training_save", "his_prednet_training_save",
             "his_danet_training_save"}


def read_config(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key, value in config.items():
        if key.startswith("path_") or key in PATH_KEYS:
            config[key] = str(path.parent / value)
    return config


def script_config(description, *, danet_training_option=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml",
                        help="YAML configuration (defaults to the repository config.yaml)")
    if danet_training_option:
        parser.add_argument("--for-danet-training", action="store_true",
                            help="Generate PredNet forecasts for the DANet training period")
    args = parser.parse_args()
    config = read_config(args.config)
    if config["time_interval"] != 3:
        parser.error("The models use a three-hour time step (time_interval: 3).")
    for key in ("forecast_horizon_hours", "danet_training_horizon_hours"):
        hours = config.get(key, 0)
        if hours < 0 or hours % 3:
            parser.error(f"{key} must be a nonnegative multiple of three hours.")
    if config.get("da_freq", 1) <= 0:
        parser.error("da_freq must be a positive number of steps.")
    if danet_training_option:
        return config, args.for_danet_training
    return config


def parse_time(value):
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value)


def timestamps(start, end, step_hours):
    if step_hours <= 0:
        raise ValueError("The time interval must be positive.")
    step = timedelta(hours=step_hours)
    while start <= end:
        yield start
        start += step


def sample_test_starts(config):
    """Select independent starts whose full verification window lies in the test period."""
    start = parse_time(config["start_test"])
    end = parse_time(config["end_test"]) - timedelta(hours=config.get("forecast_horizon_hours", 120))
    candidates = list(timestamps(start, end, config["time_interval_start"]))
    if not candidates:
        raise ValueError("The test period must contain at least one complete forecast window.")
    limit = config.get("danet_test_start_count", 100)
    if limit < 1:
        raise ValueError("danet_test_start_count must be positive.")
    rng = random.Random(config.get("random_seed", 8))
    return rng.sample(candidates, min(limit, len(candidates)))
