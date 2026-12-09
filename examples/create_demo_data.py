#!/usr/bin/env python
"""Create a tiny synthetic dataset and configuration for all six scripts."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import sys

from netCDF4 import Dataset
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from run_config import ROOT, read_config, timestamps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo"),
                        help="destination directory (default: demo)")
    output = parser.parse_args().output.resolve()
    config = read_config(ROOT / "config.yaml")
    train = datetime(2018, 1, 1)
    test = datetime(2019, 1, 1)
    nx, ny = 6, 12
    config.update(
        nx=nx, ny=ny, start_train_prednet=train.isoformat(timespec="minutes"),
        end_train_prednet=(train + timedelta(hours=9)).isoformat(timespec="minutes"),
        start_train_danet=train.isoformat(timespec="minutes"),
        end_train_danet=(train + timedelta(hours=9)).isoformat(timespec="minutes"),
        start_test=test.isoformat(timespec="minutes"),
        end_test=(test + timedelta(hours=3)).isoformat(timespec="minutes"),
        batch_size_prednet=2, batch_size_danet=2, epochs_prednet=1, epochs_danet=1,
        forecast_horizon_hours=3, danet_training_horizon_hours=9, da_freq=1,
        path_eac4="data/eac4/eac4-{}.npy", path_emis="data/emissions/{}-{}.npz",
        path_cams="data/cams/init-{}.npy", path_modis="data/modis/satellite-{}.npy",
        path_eac4_loc="data/eac4/grid.npz", path_refer="data/refer/refer-{}.npy",
        path_correlation_nc="data/eac4/correlation.nc", path_cams_oper="data/cams/oper-{}.npy",
        path_cams_5days="data/cams/start_{}/cams-{}.npy", path_figures="outputs/figures",
        path_out_5days="outputs/forecast_5days_ahead/start_{}",
        path_out_long="outputs/forecast_long/start_{}",
        path_out_da="outputs/danet_test_tempo/start_{}",
        path_out_oper="outputs/forecast_oper/start_{}",
        trained_prednet="outputs/PredNet_demo.h5", trained_danet="outputs/DANet_demo.h5",
        prednet_training_save="outputs/PredNet_demo.h5", danet_training_save="outputs/DANet_demo.h5",
        his_prednet_training_save="outputs/his_prednet.npz",
        his_danet_training_save="outputs/his_danet.npz",
    )
    for folder in ("data/eac4", "data/emissions", "data/cams", "data/modis", "data/refer"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    lon, lat = np.meshgrid(np.arange(ny) * (360 / ny), np.linspace(90, -90, nx))
    np.savez(output / config["path_eac4_loc"], lon=lon, lat=lat)
    rng = np.random.default_rng(8)
    dates = list(timestamps(train - timedelta(hours=3), train + timedelta(hours=9), 3))
    dates.extend(timestamps(test, test + timedelta(hours=3), 3))
    for valid in dates:
        stamp = valid.strftime("%Y%m%d%H")
        field = rng.random((nx, ny, 7), dtype=np.float32)
        field[..., 0] = 270 + 20 * field[..., 0]
        field[..., 1:3] = 8 * (field[..., 1:3] - 0.5)
        field[..., 3] *= 8e-8
        field[..., 4] *= 1000
        field[..., 5] = 0.05 + 0.3 * field[..., 5]
        field[..., 6] *= 40
        np.save(output / config["path_eac4"].format(stamp), field)
        for pollutant in ("bc", "oc"):
            emission = 1e-8 * rng.random((nx, ny), dtype=np.float32)
            np.savez(output / config["path_emis"].format(pollutant, stamp), emission=emission)
        satellite = np.roll(field[..., 5], -ny // 2, axis=1).copy()
        satellite[0, 0] = np.nan
        np.save(output / config["path_modis"].format(stamp), satellite)
        aerosol = field[..., [3, 5]]
        np.save(output / config["path_refer"].format(stamp), aerosol)
        np.save(output / config["path_cams_oper"].format(stamp), aerosol)
        if valid >= test:
            baseline = output / config["path_cams_5days"].format(test.strftime("%Y%m%d%H"), stamp)
            baseline.parent.mkdir(exist_ok=True)
            np.save(baseline, aerosol)
        if valid in (train, test):
            np.save(output / config["path_cams"].format(stamp), aerosol)
    # The correlation example uses two additional EAC4 aerosol channels.
    with Dataset(output / config["path_correlation_nc"], "w") as dataset:
        dataset.createDimension("latitude", nx)
        dataset.createDimension("longitude", ny)
        fields = dict(zip(("t2m", "u10", "v10", "pm2p5", "z", "aod550", "tcwv"),
                          np.moveaxis(field, -1, 0)))
        for name in ("bcaod550", "omaod550"):
            fields[name] = field[..., 5] * rng.uniform(0.05, 0.2, size=(nx, ny))
        for name, grid in fields.items():
            dataset.createVariable(name, "f4", ("latitude", "longitude"))[:] = grid
    path = output / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Saved synthetic input data and {path}")


if __name__ == "__main__":
    main()
