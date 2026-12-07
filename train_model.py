import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from app.config import FEATURES_FILE, MODELS_DIR, MODEL_PATH, COMMANDS, MAX_PAD_LEN, N_MFCC

def build_rnn_model(input_shape, num_classes):
    """
    Builds a Bidirectional LSTM (RNN) model for sequential MFCC classification.
    """
    model = Sequential([
        Input(shape=input_shape),
        Bidirectional(LSTM(128, return_sequences=True)),
        BatchNormalization(),
        Dropout(0.3),

        Bidirectional(LSTM(64)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def train_and_evaluate():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs("static", exist_ok=True)

    print("Loading extracted MFCC features...")
    data = np.load(FEATURES_FILE)
    X, y, speakers = data["X"], data["y"], data["speakers"]

    # Speaker-independent train/test split (80% speakers train, 20% unseen speakers test)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=speakers))

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(f"Train samples: {len(X_train)} | Unseen-speaker Test samples: {len(X_test)}")

    model = build_rnn_model(input_shape=(MAX_PAD_LEN, N_MFCC), num_classes=len(COMMANDS))
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)
    ]

    print("\nTraining RNN (Bi-LSTM) model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=30,
        batch_size=64,
        callbacks=callbacks
    )

    # Save trained model
    model.save(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    # Evaluate across unseen speakers
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\n=== Unseen Speaker Test Accuracy: {test_acc * 100:.2f}% ===\n")
    print(classification_report(y_test, y_pred, target_names=COMMANDS))

    # Save Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=COMMANDS, yticklabels=COMMANDS)
    plt.title(f"Confusion Matrix (Unseen Speaker Accuracy: {test_acc * 100:.2f}%)")
    plt.xlabel("Predicted Command")
    plt.ylabel("Actual Command")
    plt.tight_layout()
    plt.savefig("static/confusion_matrix.png")
    plt.close()

    # Save Training History plot
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val (Unseen Speaker) Acc")
    plt.title("Model Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Model Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("static/training_history.png")
    plt.close()
    print("Saved evaluation plots to 'static/confusion_matrix.png' and 'static/training_history.png'")

if __name__ == "__main__":
    train_and_evaluate()