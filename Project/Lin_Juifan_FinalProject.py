from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    classification_report,
)

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "seg_train"
TEST_DIR = BASE_DIR / "seg_test"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 7
EPOCHS = 30 
SEED = 42

# MODELS_TO_RUN = ["ResNet50"]
MODELS_TO_RUN = ["ResNet101", "EfficientNetB0", "VGG16"]

tf.keras.utils.set_random_seed(SEED)

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

train_eval_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

class_names = test_ds.class_names

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
train_eval_ds = train_eval_ds.prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
        layers.RandomContrast(0.2),
        layers.RandomCrop(height=200, width=200),
        layers.Resizing(IMG_SIZE[0], IMG_SIZE[1]),
    ],
    name="image_augmentation",
)


def get_preprocess_and_backbone(backbone_key):
    if backbone_key == "ResNet50":
        preprocess_fn = tf.keras.applications.resnet50.preprocess_input
        base = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet", pooling="avg"
        )
    elif backbone_key == "ResNet101":
        preprocess_fn = tf.keras.applications.resnet.preprocess_input
        base = tf.keras.applications.ResNet101(
            include_top=False, weights="imagenet", pooling="avg"
        )
    elif backbone_key == "EfficientNetB0":
        preprocess_fn = tf.keras.applications.efficientnet.preprocess_input
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", pooling="avg"
        )
    elif backbone_key == "VGG16":
        preprocess_fn = tf.keras.applications.vgg16.preprocess_input
        base = tf.keras.applications.VGG16(
            include_top=False, weights="imagenet", pooling="avg"
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone_key}")

    base.trainable = False
    return preprocess_fn, base


def build_model(backbone_key, dense_units=256, l2_reg=1e-4, dropout_rate=0.2):
    preprocess_fn, base_model = get_preprocess_and_backbone(backbone_key)

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = preprocess_fn(x)
    x = base_model(x, training=False)


    x = layers.Dense(
        dense_units,
        kernel_regularizer=regularizers.l2(l2_reg),
        use_bias=False,
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=backbone_key)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_error_curves(history, model_name):
    train_err = [1.0 - acc for acc in history.history["accuracy"]]
    val_err = [1.0 - acc for acc in history.history["val_accuracy"]]
    epochs_range = range(1, len(train_err) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_err, label="Training Error")
    plt.plot(epochs_range, val_err, label="Validation Error")
    plt.title(f"{model_name} - Training vs. Validation Error")
    plt.xlabel("Epoch")
    plt.ylabel("Classification Error (1 - Accuracy)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{model_name}_error_curve.png", dpi=150)
    plt.close()


def evaluate_dataset(model, ds):
    y_true_list = []
    for _, y in ds:
        y_true_list.append(y.numpy())
    y_true = np.concatenate(y_true_list, axis=0)
    y_prob = model.predict(ds, verbose=0)

    y_true_idx = np.argmax(y_true, axis=1)
    y_pred_idx = np.argmax(y_prob, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_idx, y_pred_idx, average="macro", zero_division=0
    )
    present_classes = np.unique(y_true_idx)
    if len(present_classes) < y_true.shape[1]:
        auc_macro = np.nan
    else:
        auc_macro = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")

    return precision, recall, auc_macro, f1, y_true_idx, y_pred_idx


summary_csv_path = OUTPUT_DIR / "model_comparison_summary.csv"
if not summary_csv_path.exists():
    with open(summary_csv_path, "w", encoding="utf-8") as f:
        f.write("Model,Split,Precision,Recall,AUC,F1\n")

for name in MODELS_TO_RUN:
    print(f"{name}:")
    model = build_model(name)

    best_weights_path = OUTPUT_DIR / f"{name}.best.weights.h5"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=0,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    if best_weights_path.exists():
        model.load_weights(best_weights_path)

    plot_error_curves(history, name)

    with open(summary_csv_path, "a", encoding="utf-8") as f:
        for split_name, ds in [
            ("Train", train_eval_ds),
            ("Validation", val_ds),
            ("Test", test_ds),
        ]:
            precision, recall, auc_macro, f1, y_true_idx, y_pred_idx = evaluate_dataset(model, ds)
            f.write(f"{name},{split_name},{precision:.6f},{recall:.6f},{auc_macro:.6f},{f1:.6f}\n")
            print(
                f"[{name} | {split_name}] "
                f"Precision: {precision:.4f} | "
                f"Recall: {recall:.4f} | "
                f"AUC: {auc_macro:.4f} | "
                f"F1: {f1:.4f}"
            )

            if split_name == "Test":
                print(
                    classification_report(
                        y_true_idx,
                        y_pred_idx,
                        target_names=class_names,
                        digits=4,
                        zero_division=0,
                    )
                )
