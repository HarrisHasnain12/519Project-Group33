"""Download, preprocess and load the Kaggle Fashion Product Images dataset."""

from multiprocessing import Pool
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

DATASET_DIR = Path(__file__).resolve().parent / "fashion_dataset"
KAGGLE_DIR = DATASET_DIR / "fashion-dataset"    # the download: styles.csv and images/
PROCESSED_PATH = DATASET_DIR / "processed.npz"  # the preprocessed data
IMAGE_SIZE = (96, 128)                          # (width, height)
MIN_IMAGES_PER_CLASS = 500                      # rarer articleTypes are dropped
SEED = 42                                       # for a repeatable split and training


def download_dataset():
    """Download the dataset (~23 GB, no login needed), unless it is already there."""
    if (KAGGLE_DIR / "images").is_dir():
        print("Fashion dataset already downloaded")
    else:
        kagglehub.dataset_download("paramaggarwal/fashion-product-images-dataset",
                                output_dir=str(DATASET_DIR))


def load_image(path):
    """Load one image, downscaled, as a uint8 array of shape (3, height, width)."""
    with Image.open(path) as image:
        image.draft("RGB", (2 * IMAGE_SIZE[0], 2 * IMAGE_SIZE[1]))  # faster JPEG decoding
        image = image.convert("RGB").resize(IMAGE_SIZE)
    return np.asarray(image).transpose(2, 0, 1)  # channels first, as PyTorch expects


def preprocess_dataset():
    """Filter classes, downscale, split 70/15/15 and save everything to PROCESSED_PATH."""
    # Keep the articleTypes with enough images (a few listed images are missing)
    df = pd.read_csv(KAGGLE_DIR / "styles.csv", on_bad_lines="skip")  # skip malformed rows
    counts = df["articleType"].value_counts()
    kept_types = counts[counts >= MIN_IMAGES_PER_CLASS].index
    df = df[df["articleType"].isin(kept_types)]
    paths = [KAGGLE_DIR / "images" / f"{i}.jpg" for i in df["id"]]
    df = df.assign(path=paths)
    df = df[df["path"].map(Path.exists)]
    labels, class_names = pd.factorize(df["articleType"], sort=True)  # names -> 0, 1, 2, ...

    # Downscale all images in parallel
    with Pool() as pool:
        images = np.stack(pool.map(load_image, df["path"], chunksize=64))

    # Stratified split: 70% train, then the remaining 30% halved into val and test
    train, rest = train_test_split(np.arange(len(labels)), train_size=0.7,
                                stratify=labels, random_state=SEED)
    val, test = train_test_split(rest, train_size=0.5, stratify=labels[rest], random_state=SEED)

    # Per-channel mean and std of the train images only (one channel at a time to save memory)
    x_train = images[train]
    mean = x_train.mean(axis=(0, 2, 3)) / 255
    std = np.array([x_train[:, channel].std() for channel in range(3)]) / 255

    # Images are saved as uint8 to save space, and normalized later, batch by batch
    np.savez(PROCESSED_PATH, class_names=class_names.to_numpy(dtype=str), mean=mean, std=std,
            x_train=x_train, y_train=labels[train],
            x_val=images[val], y_val=labels[val],
            x_test=images[test], y_test=labels[test])


def load_processed():
    """Load the preprocessed data as a dict of arrays."""
    return dict(np.load(PROCESSED_PATH))


def normalize(images, mean, std, device):
    """Move a uint8 batch to the device, scale it to [0, 1] and normalize each channel."""
    mean = torch.tensor(mean, dtype=torch.float32, device=device).view(3, 1, 1)
    std = torch.tensor(std, dtype=torch.float32, device=device).view(3, 1, 1)
    return (images.to(device).float() / 255 - mean) / std
