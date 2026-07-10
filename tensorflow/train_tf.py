"""train_tf.py — MLP binary classification bang TensorFlow/Keras (model.fit).

Phu: tf.data, Keras Sequential (BatchNorm+Dropout), model.fit, EarlyStopping callback,
save/load + inference. Cung kien truc/dataset voi ban PyTorch.
Chay trong Docker (TF chua ho tro Python 3.14 tren may):
  docker run --rm -v "<path>:/work" -w /work tensorflow/tensorflow:2.18.0 python /work/tensorflow/train_tf.py
Xuat results/tf.json.
"""
from pathlib import Path
import json
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
EPOCHS, BATCH, LR = 15, 128, 1e-3
keras.utils.set_random_seed(0)


def load(name):
    arr = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1, dtype=np.float32)
    return arr[:, :-1], arr[:, -1:]


def main():
    RESULTS.mkdir(exist_ok=True)
    Xtr, ytr = load("train")
    Xte, yte = load("test")
    d = Xtr.shape[1]

    train_ds = (tf.data.Dataset.from_tensor_slices((Xtr, ytr))
                .shuffle(4096).batch(BATCH))

    model = keras.Sequential([
        keras.layers.Input((d,)),
        keras.layers.Dense(32), keras.layers.BatchNormalization(),
        keras.layers.ReLU(), keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(LR),
                  loss="binary_crossentropy", metrics=["accuracy"])

    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                          restore_best_weights=True)
    t0 = time.perf_counter()
    hist = model.fit(train_ds, validation_data=(Xte, yte), epochs=EPOCHS,
                     callbacks=[early], verbose=0)
    train_time = time.perf_counter() - t0

    test_loss, acc = model.evaluate(Xte, yte, verbose=0)

    ckpt = RESULTS / "tf_model.keras"
    model.save(ckpt)
    reloaded = keras.models.load_model(ckpt)
    _, acc_reload = reloaded.evaluate(Xte, yte, verbose=0)

    metrics = {
        "framework": "TensorFlow/Keras",
        "version": tf.__version__,
        "device": "GPU" if tf.config.list_physical_devices("GPU") else "cpu",
        "epochs": len(hist.history["loss"]),
        "n_params": model.count_params(),
        "test_accuracy": round(float(acc), 4),
        "test_loss": round(float(test_loss), 4),
        "acc_after_reload": round(float(acc_reload), 4),
        "train_time_sec": round(train_time, 2),
        "api_style": "model.fit + tf.data + EarlyStopping callback",
    }
    (RESULTS / "tf.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
