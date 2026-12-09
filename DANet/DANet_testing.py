#!/usr/bin/env python
"""Apply DANet to a sample of the saved independent PredNet forecasts."""

from datetime import timedelta
from pathlib import Path
import sys

import numpy as np
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from forecast import aod_analysis, configure_gpu, load_normalization
from run_config import sample_test_starts, script_config, timestamps


def main():
    config = script_config(__doc__)
    horizon = timedelta(hours=config.get("forecast_horizon_hours", 120))
    starts = sample_test_starts(config)
    norms = load_normalization(config["path_norm_da"])
    configure_gpu()
    model = keras.models.load_model(config["trained_danet"], compile=False)
    for initialization in starts:
        stamp = initialization.strftime("%Y%m%d%H")
        pred_path = Path(config["path_out_5days"].format(stamp))
        output = Path(config["path_out_da"].format(stamp))
        output.mkdir(parents=True, exist_ok=True)
        for valid in timestamps(initialization, initialization + horizon, config["time_interval"]):
            prediction = pred_path / f"pred-{valid:%Y%m%d%H}.npy"
            background = np.load(prediction)[..., 1]
            satellite = np.load(config["path_modis"].format(valid.strftime("%Y%m%d%H")))
            path = output / f"da-{valid:%Y%m%d%H}.npy"
            np.save(path, aod_analysis(model, background, satellite, norms))
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
