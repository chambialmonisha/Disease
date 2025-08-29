import os
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -----------------------------
# Load Data
# -----------------------------
def load_data(train_dir, val_dir, img_size=(180, 180)):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        class_mode='binary',   # ✅ Binary mode
        batch_size=32
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        class_mode='binary',
        batch_size=32
    )

    return train_generator, val_generator


# -----------------------------
# Build Model
# -----------------------------
def build_model(input_shape=(180, 180, 3)):
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.3),  # ✅ Lower dropout

        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')  # ✅ Single neuron for binary
    ])
    return model


# -----------------------------
# Plot Accuracy
# -----------------------------
def plot_accuracy(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    epochs = range(len(acc))

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, acc, 'r', label='Training accuracy')
    plt.plot(epochs, val_acc, 'b', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.show()


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    # Define dataset paths
    base_dir = "Pneumothorax/PRO-M3-Pneumothorax-Image-Dataset-main"
    train_path = os.path.join(base_dir, "training_dataset")
    val_path = os.path.join(base_dir, "validation_dataset")

    # Load and preprocess data
    train_gen, val_gen = load_data(train_path, val_path)

    # Build, compile, and train model
    model = build_model()
    model.summary()
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

    history = model.fit(
        train_gen,
        epochs=15,
        validation_data=val_gen,
        verbose=True
    )

    # Save the model
    model.save("Pneumothorax.h5")
    print("Model saved as Pneumothorax.h5")

    # Plot training and validation accuracy
    plot_accuracy(history)
