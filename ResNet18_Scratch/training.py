"""Train and evaluate the ResNet-18, and plot the results."""

import time

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import normalize

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")   # Apple GPU
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")  # NVIDIA GPU
else:
    DEVICE = torch.device("cpu")


def make_loader(images, labels, batch_size, shuffle=False):
    """Batch the images and labels."""
    dataset = TensorDataset(torch.from_numpy(images), torch.from_numpy(labels))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(model, train_loader, val_loader, num_epochs, lr, mean, std):
    """Train with AdamW and a one-cycle learning rate schedule.

    Prints the losses and times, and returns the history: the train and val loss of every
    epoch, and the total training time in minutes.
    """
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=num_epochs, steps_per_epoch=len(train_loader))
    history = {"train": [], "val": []}  # average loss of each epoch
    start = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        model.train()  # batch norm uses the statistics of each batch
        total_loss = 0.0

        for images, labels in train_loader:
            # Forward pass
            logits = model(normalize(images, mean, std, DEVICE))
            loss = F.cross_entropy(logits, labels.to(DEVICE))
            # Backward pass and weight update
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()  # the learning rate changes every batch
            total_loss += loss.item() * len(labels)  # the last batch is smaller

        train_loss = total_loss / len(train_loader.dataset)
        val_loss, _, _ = evaluate(model, val_loader, mean, std)
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        seconds = time.time() - epoch_start
        print(f"Epoch {epoch}/{num_epochs} - train loss {train_loss:.4f} - "
            f"val loss {val_loss:.4f} - {seconds:.1f}s")

    history["minutes"] = (time.time() - start) / 60
    print(f"Total training time: {history['minutes']:.1f} min")
    return history


@torch.no_grad()
def evaluate(model, loader, mean, std):
    """Return the average loss, true labels and predicted labels."""
    model.eval()  # batch norm uses the statistics saved during training
    logits = []

    for images, _ in loader:
        inputs = normalize(images, mean, std, DEVICE)
        logits.append(model(inputs).cpu())

    logits = torch.cat(logits)
    labels = loader.dataset.tensors[1]  # same order as logits, as long as shuffle=False
    loss = F.cross_entropy(logits, labels).item()
    predictions = logits.argmax(dim=1)  # the class with the highest score
    return loss, labels, predictions


def plot_loss_curves(history, title):
    """Plot the train and val loss per epoch."""
    epochs = range(1, len(history["train"]) + 1)
    plt.plot(epochs, history["train"], label="train")
    plt.plot(epochs, history["val"], label="val")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.show()


def show_test_results(y_true, y_pred, class_names, title):
    """Print the macro-F1 and plot the confusion matrix.

    Rows are true classes and columns are predictions; each row sums to 1.
    """
    # macro-F1 is the unweighted mean of the F1 of each class, so rare classes count equally
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"{title} - test macro-F1: {macro_f1:.4f}")
    _, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=range(len(class_names)), display_labels=class_names,
        normalize="true", values_format=".2f", xticks_rotation=90, colorbar=False,
        text_kw={"fontsize": 7}, ax=ax)
    ax.set_title(title)
    plt.show()
