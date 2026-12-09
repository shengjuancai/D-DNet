"""Gridded samples for PredNet and DANet."""

import math
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
from tensorflow import keras


def normalize(values, bounds):
    lower, upper = bounds
    return (values - lower) / (upper - lower)


def danet_input(background, satellite, norms):
    """Return normalized AOD and satellite-minus-forecast channels."""
    background = np.asarray(background, dtype=np.float32)
    aligned = np.roll(satellite, background.shape[1] // 2, axis=1)
    observation = np.asarray(aligned, dtype=np.float32)
    missing = np.isnan(observation)
    observation[missing] = background[missing]
    return np.stack(
        [normalize(background, norms["aod550"]),
         normalize(observation - background, norms["aod550_diff"])],
        axis=-1,
    )


class sample_generator_prednet(keras.utils.Sequence):
    def __init__(self, path_eac4, path_emis, indices, nx, ny, nfr, batch_size,
                 features, emis_list, labels, dic_norm, mode="train"):
        self.path_eac4 = path_eac4
        self.path_emis = path_emis
        self.indices = indices
        self.nx = nx
        self.ny = ny
        self.nfr = nfr
        self.batch_size = batch_size
        self.features = features
        self.emis_list = emis_list
        self.labels = labels
        self.dic_norm = dic_norm
        self.training = mode != "inference"

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch_size)

    def __getitem__(self, idx):
        dates = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        n_external = len(self.features) + len(self.emis_list)
        x = np.zeros((len(dates), self.nfr, self.nx, self.ny, n_external + 1), dtype=np.float32)
        y = None
        if self.training:
            y = np.empty((len(dates), self.nfr, self.nx, self.ny, len(self.labels)),
                         dtype=np.float32)
        for sample, valid in enumerate(dates):
            for frame in range(self.nfr):
                current = valid - timedelta(hours=3 * (self.nfr - 1 - frame))
                stamp = current.strftime("%Y%m%d%H")
                field = np.load(self.path_eac4.format(stamp))
                for channel, (name, index) in enumerate(self.features.items()):
                    x[sample, frame, ..., channel] = normalize(field[..., index], self.dic_norm[name])
                for channel, name in enumerate(self.emis_list, len(self.features)):
                    with np.load(self.path_emis.format(name, stamp)) as emissions:
                        x[sample, frame, ..., channel] = normalize(
                            emissions[emissions.files[-1]], self.dic_norm[name])
                if self.training:
                    for channel, (name, index) in enumerate(self.labels.items()):
                        y[sample, frame, ..., channel] = normalize(field[..., index], self.dic_norm[name])
                    previous = (current - timedelta(hours=3)).strftime("%Y%m%d%H")
                    previous_field = np.load(self.path_eac4.format(previous))
                    x[sample, frame, ..., -1] = normalize(
                        previous_field[..., self.labels["aod550"]], self.dic_norm["aod550"])
        return x, y


class sample_generator_danet(keras.utils.Sequence):
    def __init__(self, path_pred, path_obs, path_refer, indices, batch_size,
                 nx, ny, dic_norm, n_feature=2):
        self.path_obs = path_obs
        self.path_refer = path_refer
        self.file_list = indices
        self.batch_size = batch_size
        self.nx = nx
        self.ny = ny
        self.dic_norm = dic_norm
        self.n_feature = n_feature

    def __len__(self):
        return math.ceil(len(self.file_list) / self.batch_size)

    def __getitem__(self, idx):
        files = self.file_list[idx * self.batch_size : (idx + 1) * self.batch_size]
        x = np.empty((len(files), 1, self.nx, self.ny, self.n_feature), dtype=np.float32)
        y = np.empty((len(files), 1, self.nx, self.ny), dtype=np.float32)
        for sample, filename in enumerate(files):
            match = re.search(r"(\d{10})\.npy$", Path(filename).name)
            if match is None:
                raise ValueError(f"Missing valid-time timestamp in {filename}")
            stamp = match[1]
            background = np.asarray(np.load(filename)[..., 1], dtype=np.float32)
            satellite = np.load(self.path_obs.format(stamp))
            x[sample, 0] = danet_input(background, satellite, self.dic_norm)
            reference = np.asarray(np.load(self.path_refer.format(stamp))[..., 5], dtype=np.float32)
            y[sample, 0] = normalize(reference - background, self.dic_norm["aod550_diff"])
        return x, y
