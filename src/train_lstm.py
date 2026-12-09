# Antrenare model LSTM bidirectional.
# Rulare: python -m src.train_lstm
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DATA_PROCESSED, MODELS_DIR, REPORTS_FIGURES, REPORTS_METRICS,
    SEED, BATCH_SIZE, EPOCHS, PATIENCE, LEARNING_RATE,
    LSTM_UNITS_1, LSTM_UNITS_2, LSTM_DROPOUT
)


# Fixeaza seed-urile (numpy, tensorflow, hash) pentru rezultate reproductibile.
def set_seeds(seed):
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def build_lstm(seq_len, n_features):
    # Stacked Bidirectional LSTM:
    # - Bidirectional LSTM (128 units) cu return_sequences
    # - LSTM (64 units)
    # - BatchNormalization
    # - Dropout(0.2)
    # - Dense(32) -> Dense(1)
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(seq_len, n_features))

    # Strat 1: Bidirectional LSTM
    x = layers.Bidirectional(
        layers.LSTM(LSTM_UNITS_1, return_sequences=True)
    )(inputs)
    x = layers.Dropout(LSTM_DROPOUT)(x)

    # Strat 2: LSTM
    x = layers.LSTM(LSTM_UNITS_2, return_sequences=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(LSTM_DROPOUT)(x)

    # Head
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1)(x)

    model = keras.Model(inputs, outputs, name="LSTM_RUL")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae"),
                 keras.metrics.RootMeanSquaredError(name="rmse")]
    )
    return model


# Pipeline de antrenare LSTM: incarca ferestrele preprocesate, construieste si
# antreneaza reteaua (cu early stopping), salveaza modelul, metricile si curba de invatare.
def main():
    print("Antrenare model LSTM")

    set_seeds(SEED)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_FIGURES, exist_ok=True)
    os.makedirs(REPORTS_METRICS, exist_ok=True)

    # Incarca date
    data = np.load(os.path.join(DATA_PROCESSED, "dataset_windows.npz"))
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    seq_len, n_features = X_train.shape[1], X_train.shape[2]
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}")

    # Construieste model
    model = build_lstm(seq_len, n_features)
    model.summary()

    # Callbacks
    import tensorflow as tf
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3,
            min_lr=1e-6, verbose=1
        )
    ]

    # Antrenare
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # Salvare model
    model_path = os.path.join(MODELS_DIR, "lstm.keras")
    model.save(model_path)
    print(f"  Model salvat: {model_path}")

    # Salvare history ca JSON
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    history_path = os.path.join(REPORTS_METRICS, "lstm_history.json")
    with open(history_path, "w") as f:
        json.dump(history_dict, f, indent=2)
    print(f"  History salvat: {history_path}")

    # Metrici finale
    val_results = model.evaluate(X_val, y_val, verbose=0)
    val_loss = float(val_results[0])
    val_mae = float(val_results[1])
    val_rmse = float(val_results[2])
    val_mse = val_loss  # loss = MSE
    metrics = {
        "model": "LSTM",
        "val_loss": val_loss,
        "val_mse": val_mse,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "epochs_trained": len(history.history["loss"]),
        "architecture": (
            f"Bidirectional(LSTM({LSTM_UNITS_1})) -> Dropout({LSTM_DROPOUT}) -> "
            f"LSTM({LSTM_UNITS_2}) -> BatchNorm -> Dropout({LSTM_DROPOUT}) -> "
            f"Dense(32,relu) -> Dense(1)"
        ),
        "seq_len": seq_len,
        "n_features": n_features
    }
    metrics_path = os.path.join(REPORTS_METRICS, "lstm_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrici salvate: {metrics_path}")
    print(f"  Val Loss: {val_loss:.4f}, Val MSE: {val_mse:.4f}, Val MAE: {val_mae:.4f}, Val RMSE: {val_rmse:.4f}")

    # Learning curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train Loss", color="#2196F3")
    axes[0].plot(history.history["val_loss"], label="Val Loss", color="#FF5722")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("LSTM — Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["mae"], label="Train MAE", color="#2196F3")
    axes[1].plot(history.history["val_mae"], label="Val MAE", color="#FF5722")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("LSTM — MAE")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("LSTM Learning Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "lstm_learning_curve.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: lstm_learning_curve.png")


    print("\n  TRAIN LSTM — OK")


if __name__ == "__main__":
    main()
