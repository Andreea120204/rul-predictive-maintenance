# Antrenare model Transformer (encoder cu self-attention).
# Rulare: python -m src.train_transformer
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DATA_PROCESSED, MODELS_DIR, REPORTS_FIGURES, REPORTS_METRICS,
    SEED, BATCH_SIZE, EPOCHS, PATIENCE, LEARNING_RATE,
    TF_NUM_HEADS, TF_KEY_DIM, TF_FF_DIM, TF_DROPOUT, TF_NUM_BLOCKS
)


# Fixeaza seed-urile (numpy, tensorflow, hash) pentru rezultate reproductibile.
def set_seeds(seed):
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def positional_encoding(seq_len, d_model):
    # Genereaza positional encoding sinusoidal.
    import tensorflow as tf
    positions = np.arange(seq_len)[:, np.newaxis]
    dims = np.arange(d_model)[np.newaxis, :]
    angles = positions / np.power(10000, (2 * (dims // 2)) / d_model)
    angles[:, 0::2] = np.sin(angles[:, 0::2])
    angles[:, 1::2] = np.cos(angles[:, 1::2])
    return tf.constant(angles[np.newaxis, :, :], dtype=tf.float32)


def build_transformer(seq_len, n_features):
    # Construieste modelul Transformer encoder cu parametrii din config.py.
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(seq_len, n_features))

    # Proiectie liniara la dimensiunea model
    d_model = TF_FF_DIM
    x = layers.Dense(d_model)(inputs)

    # Positional encoding sinusoidal
    pos_enc = positional_encoding(seq_len, d_model)
    x = x + pos_enc

    # Transformer encoder blocks
    attention_layers = []
    for block_idx in range(TF_NUM_BLOCKS):
        # Multi-Head Self-Attention
        attn_layer = layers.MultiHeadAttention(
            num_heads=TF_NUM_HEADS,
            key_dim=TF_KEY_DIM,
            dropout=TF_DROPOUT,
            name=f"mha_block_{block_idx}"
        )
        attention_layers.append(attn_layer)
        attn_output = attn_layer(x, x)
        attn_output = layers.Dropout(TF_DROPOUT)(attn_output)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)

        # Feed-Forward Network
        ffn_output = layers.Dense(TF_FF_DIM, activation="relu")(x)
        ffn_output = layers.Dense(d_model)(ffn_output)
        ffn_output = layers.Dropout(TF_DROPOUT)(ffn_output)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn_output)

    # Global Average Pooling
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(TF_DROPOUT)(x)
    outputs = layers.Dense(1)(x)

    model = keras.Model(inputs, outputs, name="Transformer_RUL")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae"),
                 keras.metrics.RootMeanSquaredError(name="rmse")]
    )
    return model


# Pipeline de antrenare Transformer: incarca ferestrele, construieste encoder-ul cu
# self-attention, antreneaza (early stopping) si salveaza modelul, metricile si curba de invatare.
def main():
    print("Antrenare model Transformer")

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
    model = build_transformer(seq_len, n_features)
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
    model_path = os.path.join(MODELS_DIR, "transformer.keras")
    model.save(model_path)
    print(f"  Model salvat: {model_path}")

    # Salvare history ca JSON
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    history_path = os.path.join(REPORTS_METRICS, "transformer_history.json")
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
        "model": "Transformer",
        "val_loss": val_loss,
        "val_mse": val_mse,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "epochs_trained": len(history.history["loss"]),
        "architecture": (
            f"Dense({TF_FF_DIM}) + PosEnc -> "
            f"{TF_NUM_BLOCKS}x[MHA({TF_NUM_HEADS}h,{TF_KEY_DIM}d) + FFN({TF_FF_DIM})] -> "
            f"GAP -> Dense(64,relu) -> Dense(1)"
        ),
        "seq_len": seq_len,
        "n_features": n_features
    }
    metrics_path = os.path.join(REPORTS_METRICS, "transformer_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrici salvate: {metrics_path}")
    print(f"  Val Loss: {val_loss:.4f}, Val MSE: {val_mse:.4f}, Val MAE: {val_mae:.4f}, Val RMSE: {val_rmse:.4f}")

    # Learning curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train Loss", color="#9C27B0")
    axes[0].plot(history.history["val_loss"], label="Val Loss", color="#FF9800")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Transformer — Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["mae"], label="Train MAE", color="#9C27B0")
    axes[1].plot(history.history["val_mae"], label="Val MAE", color="#FF9800")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Transformer — MAE")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Transformer Learning Curves", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS_FIGURES, "transformer_learning_curve.png"), dpi=150)
    plt.close(fig)
    print("  Salvat: transformer_learning_curve.png")


    print("\n  TRAIN TRANSFORMER — OK")


if __name__ == "__main__":
    main()
