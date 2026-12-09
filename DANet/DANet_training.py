#!/usr/bin/env python
"""Train DANet from PredNet forecasts, MODIS observations and reference AOD."""

from datetime import timedelta
from pathlib import Path
import random
import sys

from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from forecast import configure_gpu, load_normalization
from model_define import DANet
from run_config import parse_time, script_config, timestamps
from sample_generators import sample_generator_danet
from training import custom_loss, fit_model


def main():
    config = script_config(__doc__)
    start = parse_time(config["start_train_danet"])
    end = parse_time(config["end_train_danet"])
    horizon = timedelta(hours=config.get("danet_training_horizon_hours", 45))
    paths = []
    for initialization in timestamps(start, end, config["time_interval_start"]):
        directory = Path(config["path_out_5days"].format(initialization.strftime("%Y%m%d%H")))
        for valid in timestamps(initialization, min(initialization + horizon, end), config["time_interval"]):
            paths.append(directory / f"pred-{valid:%Y%m%d%H}.npy")
    count = min(config.get("danet_train_sample_count", 5840), len(paths))
    if count < 2:
        raise ValueError("DANet training needs at least two forecast samples.")
    seed = config.get("random_seed", 8)
    selected = random.Random(seed).sample(paths, count)
    missing = next((path for path in selected if not path.is_file()), None)
    if missing is not None:
        raise FileNotFoundError(
            f"Missing {missing}. Generate the inputs with "
            "PredNet_forecasting_5days.py --for-danet-training and the same configuration.")
    train, validation = train_test_split(selected, test_size=0.1, random_state=seed)
    configure_gpu()
    nx, ny = config["nx"], config["ny"]
    norms = load_normalization(config["path_norm_da"])
    train_data = sample_generator_danet(
        None, config["path_modis"], config["path_eac4"], train,
        config["batch_size_danet"], nx, ny, norms)
    validation_data = sample_generator_danet(
        None, config["path_modis"], config["path_eac4"], validation,
        config["batch_size_danet"], nx, ny, norms)
    strategy = tf.distribute.get_strategy()
    if len(tf.config.list_physical_devices("GPU")) > 1:
        strategy = tf.distribute.MirroredStrategy()
    with strategy.scope():
        model = DANet((None, nx, ny, 2), 1)
        model.compile(loss=custom_loss, optimizer=keras.optimizers.Adam(learning_rate=0.01))
    fit_model(model, train_data, validation_data, config["epochs_danet"],
              config["danet_training_save"], config["his_danet_training_save"],
              train_samples=len(train), validation_samples=len(validation))


if __name__ == "__main__":
    main()
