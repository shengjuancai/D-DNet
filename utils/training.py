"""Model fitting shared by the training entry points."""

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras


def custom_loss(y_actual, y_pred):
    return tf.reduce_mean(tf.square(y_pred - y_actual)) * 1e7


def fit_model(model, train_data, validation_data, epochs, model_path, history_path,
              *, train_samples, validation_samples):
    for path in (model_path, history_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=5),
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", mode="min",
                                        save_best_only=True, verbose=1),
    ]
    model.summary()
    # Keep the published number of steps and allow small example datasets.
    history = model.fit(
        train_data, validation_data=validation_data, epochs=epochs, callbacks=callbacks,
        steps_per_epoch=max(1, train_samples // train_data.batch_size),
        validation_steps=max(1, validation_samples // validation_data.batch_size),
    )
    np.savez(history_path, loss=history.history["loss"], val_loss=history.history["val_loss"])
    print(f"Saved training history to {history_path}")
