# =====================================
# train.py — Model definition, training,
#             and MLflow experiment tracking
# =====================================

import mlflow
import mlflow.tensorflow
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")                          # headless — saves plots to disk
import matplotlib.pyplot as plt
import time
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

import config as cfg                          # ← single source of truth


# =====================================
# 1. MLflow Setup
# =====================================
# mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT_NAME)
mlflow.set_tracking_uri("sqlite:///mlflow.db")   # add this line
mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT_NAME)


# =====================================
# 2. Data Generators
# =====================================
def build_generators():
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=cfg.ROTATION_RANGE,
        width_shift_range=cfg.WIDTH_SHIFT,
        height_shift_range=cfg.HEIGHT_SHIFT,
        zoom_range=cfg.ZOOM_RANGE,
        shear_range=cfg.SHEAR_RANGE,
        horizontal_flip=cfg.HORIZONTAL_FLIP,
        brightness_range=cfg.BRIGHTNESS_RANGE,
        fill_mode=cfg.FILL_MODE,
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        cfg.TRAIN_DIR,
        target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        batch_size=cfg.BATCH_SIZE,
        class_mode="binary",
        subset="training",
    )

    val_gen = val_datagen.flow_from_directory(
        cfg.VALID_DIR,
        target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        batch_size=cfg.BATCH_SIZE,
        class_mode="binary",
        subset="validation",
    )

    return train_gen, val_gen


# =====================================
# 3. Model Builder
# =====================================
def build_model():
    base_model = MobileNetV2(
        weights=cfg.BASE_MODEL_WEIGHTS,
        include_top=False,
        input_shape=(cfg.IMG_SIZE, cfg.IMG_SIZE, 3),
    )

    # Freeze all except the last N layers
    for layer in base_model.layers[: -cfg.UNFREEZE_LAST_N]:
        layer.trainable = False
    for layer in base_model.layers[-cfg.UNFREEZE_LAST_N :]:
        layer.trainable = True

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    # x = Dense(cfg.DENSE_UNITS, activation="relu")(x)
    x = Dense(cfg.DENSE_UNITS, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = Dropout(cfg.DROPOUT_RATE)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


# =====================================
# 4. Plot Helper  (saves to disk so
#    MLflow can log them as artifacts)
# =====================================
def save_plots(history):
    # Accuracy
    plt.figure()
    plt.plot(history.history["accuracy"],     label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.legend()
    plt.title("Accuracy")
    plt.tight_layout()
    plt.savefig("accuracy.png")
    plt.close()

    # Loss
    plt.figure()
    plt.plot(history.history["loss"],     label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.legend()
    plt.title("Loss")
    plt.tight_layout()
    plt.savefig("loss.png")
    plt.close()


# =====================================
# 5. Main Training Loop with MLflow
# =====================================
def main():
    train_gen, val_gen = build_generators()
    model = build_model()
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=cfg.EARLY_STOP_PATIENCE,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=cfg.REDUCE_LR_FACTOR,
            patience=cfg.REDUCE_LR_PATIENCE,
            min_lr=cfg.REDUCE_LR_MIN,
        ),
    ]

    

    run_name = f"run-{int(time.time())}"
    with mlflow.start_run(run_name=run_name):

        # --- Log every parameter from config ---
        mlflow.log_params({
            "img_size":            cfg.IMG_SIZE,
            "batch_size":          cfg.BATCH_SIZE,
            "epochs":              cfg.EPOCHS,
            "learning_rate":       cfg.LEARNING_RATE,
            "unfreeze_last_n":     cfg.UNFREEZE_LAST_N,
            "dense_units":         cfg.DENSE_UNITS,
            "dropout_rate":        cfg.DROPOUT_RATE,
            "early_stop_patience": cfg.EARLY_STOP_PATIENCE,
            "reduce_lr_factor":    cfg.REDUCE_LR_FACTOR,
            "reduce_lr_patience":  cfg.REDUCE_LR_PATIENCE,
            "rotation_range":      cfg.ROTATION_RANGE,
            "zoom_range":          cfg.ZOOM_RANGE,
            "shear_range":         cfg.SHEAR_RANGE,
            "horizontal_flip":     cfg.HORIZONTAL_FLIP,
        })

        # --- Train ---
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=cfg.EPOCHS,
            callbacks=callbacks,
        )

        # --- Log per-epoch metrics ---
        for epoch, (acc, val_acc, loss, val_loss) in enumerate(zip(
            history.history["accuracy"],
            history.history["val_accuracy"],
            history.history["loss"],
            history.history["val_loss"],
        )):
            mlflow.log_metrics(
                {
                    "train_accuracy": acc,
                    "val_accuracy":   val_acc,
                    "train_loss":     loss,
                    "val_loss":       val_loss,
                },
                step=epoch,
            )

        # --- Log best summary metrics ---
        mlflow.log_metrics({
            "best_val_accuracy": max(history.history["val_accuracy"]),
            "best_val_loss":     min(history.history["val_loss"]),
        })

        # --- Save & log plots ---
        save_plots(history)
        mlflow.log_artifact("accuracy.png")
        mlflow.log_artifact("loss.png")

        # --- Log the trained model ---
        mlflow.tensorflow.log_model(model, name="model")
        mlflow.log_artifact(__file__)

        print("\n Run complete. Launch the UI with:  mlflow ui")


if __name__ == "__main__":
    main()
