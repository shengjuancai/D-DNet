"""Forecasting with the published PredNet and DANet models."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from run_config import timestamps
from sample_generators import danet_input, normalize, sample_generator_prednet


def load_normalization(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def configure_gpu():
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)


def aod_analysis(model, background, satellite, norms):
    inputs = danet_input(background, satellite, norms)[None, None, ...]
    aod_min, aod_max = norms["aod550"]
    diff_min, diff_max = norms["aod550_diff"]
    background = inputs[0, 0, ..., 0] * (aod_max - aod_min) + aod_min
    correction = model(inputs, training=False).numpy()[0, 0, ..., 0]
    return background + (correction * (diff_max - diff_min) + diff_min)


def run_prednet(config, windows, output_pattern, *, assimilate=False):
    nx, ny = config["nx"], config["ny"]
    labels = config["labels_prednet"]
    norms = load_normalization(config["path_norm_pred"])
    configure_gpu()
    model = keras.models.load_model(config["trained_prednet"], compile=False)
    if assimilate:
        da_model = keras.models.load_model(config["trained_danet"], compile=False)
        da_norms = load_normalization(config["path_norm_da"])
    prefix = "oper" if assimilate else "pred"
    for start, end in windows:
        print(f"Forecast starting {start}", flush=True)
        start_stamp = start.strftime("%Y%m%d%H")
        output = Path(output_pattern.format(start_stamp))
        output.mkdir(parents=True, exist_ok=True)
        initial = np.load(config["path_cams"].format(start_stamp))[..., :2]
        np.save(output / f"{prefix}-{start_stamp}.npy", initial)
        previous_aod = normalize(initial[..., 1], norms["aod550"])
        valid_times = list(timestamps(start, end, config["time_interval"]))[1:]
        inputs = sample_generator_prednet(
            config["path_eac4"], config["path_emis"], valid_times, nx, ny, 1, 1,
            config["features_prednet"], config["emis_list"], labels, norms,
            mode="inference",
        )
        for step, valid in enumerate(valid_times, start=1):
            model_input, _ = inputs[step - 1]
            model_input[0, -1, ..., -1] = previous_aod
            prediction = model(model_input, training=False).numpy()[0, 0]
            previous_aod = prediction[..., 1]
            output_field = prediction.astype(np.float64) if assimilate else prediction.copy()
            for channel, label in enumerate(labels):
                lower, upper = norms[label]
                output_field[..., channel] = output_field[..., channel] * (upper - lower) + lower
            path = output / f"{prefix}-{valid:%Y%m%d%H}.npy"
            if assimilate and step % config["da_freq"] == 0:
                satellite = np.load(config["path_modis"].format(valid.strftime("%Y%m%d%H")))
                analysis = aod_analysis(da_model, output_field[..., 1], satellite, da_norms)
                output_field[..., 1] = analysis
                previous_aod = normalize(analysis, norms["aod550"])
            np.save(path, output_field)
            print(f"Saved {path}", flush=True)
