import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

def train_mnist_model():
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Preprocess the data
    # Reshape to (28, 28, 1) and normalize to [0, 1]
    x_train = x_train.reshape((60000, 28, 28, 1)).astype('float32') / 255
    x_test = x_test.reshape((10000, 28, 28, 1)).astype('float32') / 255

    # Define the CNN model
    model = models.Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Reduce dataset size for CPU efficiency
    subset_size = 10000
    x_train = x_train[:subset_size]
    y_train = y_train[:subset_size]
    print(f"Reduced training set to {subset_size} samples.")

    print("Training model...")
    model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.1)

    print("Evaluating model...")
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {test_acc:.4f}")

    # Save the model
    model_dir = os.path.join('..', 'backend', 'models')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    model_path = os.path.join(model_dir, 'mnist_model.keras')
    model.save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_mnist_model()
