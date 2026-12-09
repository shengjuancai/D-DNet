#!/usr/bin/env python
"""Train PredNet and save the best validation checkpoint."""

from pathlib import Path
import sys

from sklearn.model_selection import train_test_split
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from forecast import configure_gpu, load_normalization
from model_define import PredNet
from run_config import parse_time, script_config, timestamps
from sample_generators import sample_generator_prednet
from training import custom_loss, fit_model


def main():
    config = script_config(__doc__)
    start = parse_time(config["start_train_prednet"])
    end = parse_time(config["end_train_prednet"])
    dates = list(timestamps(start, end, config["time_interval"]))
    if len(dates) < 2:
        raise ValueError("PredNet training needs at least two timestamps.")
    seed = config.get("random_seed", 8)
    train, validation = train_test_split(dates, test_size=0.1, random_state=seed)
    configure_gpu()
    nx, ny = config["nx"], config["ny"]
    features = config["features_prednet"]
    emissions = config["emis_list"]
    labels = config["labels_prednet"]
    norms = load_normalization(config["path_norm_pred"])
    settings = (nx, ny, config["nframe"], config["batch_size_prednet"], features,
                emissions, labels, norms)
    train_data = sample_generator_prednet(config["path_eac4"], config["path_emis"], train, *settings)
    validation_data = sample_generator_prednet(
        config["path_eac4"], config["path_emis"], validation, *settings)
    model = PredNet((None, nx, ny, len(features) + len(emissions) + 1))
    model.compile(loss=custom_loss, optimizer=keras.optimizers.Adam(learning_rate=0.01))
    fit_model(model, train_data, validation_data, config["epochs_prednet"],
              config["prednet_training_save"], config["his_prednet_training_save"],
              train_samples=len(train), validation_samples=len(validation))


if __name__ == "__main__":
    main()
