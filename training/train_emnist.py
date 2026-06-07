import requests
import zipfile
import os
import numpy as np
import tensorflow as tf
import struct
import gzip
from tensorflow.keras import layers, models
from tqdm import tqdm

def download_emnist_manually():
    cache_dir = os.path.expanduser('~/.cache/emnist')
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    
    zip_path = os.path.join(cache_dir, 'emnist.zip')
    
    # Official updated URL
    url = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
    
    # Check if file exists and is valid
    if os.path.exists(zip_path):
        try:
            with zipfile.ZipFile(zip_path) as zf:
                if zf.testzip() is None:
                    print("Valid EMNIST dataset found in cache.")
                    return
        except:
            print("Cached EMNIST zip is invalid. Re-downloading...")
            os.remove(zip_path)

    print(f"Downloading EMNIST dataset from {url}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(zip_path, 'wb') as f, tqdm(
        desc="Downloading",
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = f.write(data)
            bar.update(size)
    print("Download complete.")


def parse_idx(fd):
    """Parse an IDX file descriptor."""
    header = fd.read(4)
    if len(header) != 4:
        raise ValueError("Invalid IDX file header")
    
    magic, data_type, ndim = struct.unpack('>HBB', header)
    
    # Read dimensions
    dims = []
    for _ in range(ndim):
        dims.append(struct.unpack('>I', fd.read(4))[0])
    
    # Read data
    data = np.frombuffer(fd.read(), dtype=np.uint8)
    return data.reshape(dims)


def load_emnist_balanced():
    """Manually load EMNIST balanced dataset from the cached zip file."""
    cache_dir = os.path.expanduser('~/.cache/emnist')
    zip_path = os.path.join(cache_dir, 'emnist.zip')
    
    if not os.path.exists(zip_path):
        download_emnist_manually()

    x_train, y_train, x_test, y_test = None, None, None, None
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Balanced subset files
        # Training
        with z.open('gzip/emnist-balanced-train-images-idx3-ubyte.gz') as f:
            with gzip.GzipFile(fileobj=f) as gz:
                x_train = parse_idx(gz)
                # EMNIST images are transposed by default, we need to fix this
                x_train = x_train.transpose(0, 2, 1)
        with z.open('gzip/emnist-balanced-train-labels-idx1-ubyte.gz') as f:
            with gzip.GzipFile(fileobj=f) as gz:
                y_train = parse_idx(gz)
        
        # Test
        with z.open('gzip/emnist-balanced-test-images-idx3-ubyte.gz') as f:
            with gzip.GzipFile(fileobj=f) as gz:
                x_test = parse_idx(gz)
                x_test = x_test.transpose(0, 2, 1)
        with z.open('gzip/emnist-balanced-test-labels-idx1-ubyte.gz') as f:
            with gzip.GzipFile(fileobj=f) as gz:
                y_test = parse_idx(gz)
                
    return (x_train, y_train), (x_test, y_test)

def train_emnist_model():
    print("Ensuring EMNIST dataset is available...")
    download_emnist_manually()
    
    print("Loading EMNIST 'balanced' dataset (using custom parser)...")
    (x_train, y_train), (x_test, y_test) = load_emnist_balanced()

    # Reduce dataset size for CPU efficiency as requested
    subset_size = 20000
    x_train = x_train[:subset_size]
    y_train = y_train[:subset_size]
    print(f"Reduced training set to {subset_size} samples for CPU efficiency.")

    # Preprocess the data
    # Reshape and normalize
    x_train = x_train.reshape((-1, 28, 28, 1)).astype('float32') / 255
    x_test = x_test.reshape((-1, 28, 28, 1)).astype('float32') / 255

    num_classes = 47 # Fixed for EMNIST Balanced
    print(f"Number of classes: {num_classes}")

    # Define the CNN model
    model = models.Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Flatten(),
        
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("Training model...")
    # Using 10 epochs for faster CPU training on a smaller subset
    model.fit(x_train, y_train, epochs=10, batch_size=128, validation_split=0.1)

    print("Evaluating model...")
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {test_acc:.4f}")

    # Save the model
    model_dir = os.path.join('..', 'backend', 'models')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    model_path = os.path.join(model_dir, 'emnist_model.keras')
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Save labels mapping for the backend
    labels = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt" # Standard EMNIST mapping for 'balanced'
    with open(os.path.join(model_dir, 'emnist_labels.txt'), 'w') as f:
        f.write(labels)

if __name__ == "__main__":
    train_emnist_model()
