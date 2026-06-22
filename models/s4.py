import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import onnx
from torch.utils.data import TensorDataset, DataLoader
import pywt
import os
import h5py
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from torchinfo import summary

from models.s4_source.s4.s4 import S4
from models.s4_source.s4.s4d import S4D
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
import random
from utils.data_preprocessing import read_data
from torchsummary import summary
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Dropout broke in PyTorch 1.11
if tuple(map(int, torch.__version__.split('.')[:2])) == (1, 11):
    print("WARNING: Dropout is bugged in PyTorch 1.11. Results may be worse.")
    dropout_fn = nn.Dropout
if tuple(map(int, torch.__version__.split('.')[:2])) >= (1, 12):
    dropout_fn = nn.Dropout1d
else:
    dropout_fn = nn.Dropout2d

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

# Config
PATH = r"C:\Users\oladipea.ECECS\Documents\Interpretability_Analysis_ICANN26\data"
SAMPLING_RATE = 500
PRE_PEAK_SAMPLES = 99
POST_PEAK_SAMPLES = 201
SEGMENT_LENGTH = PRE_PEAK_SAMPLES + POST_PEAK_SAMPLES  # 300
BATCH_SIZE = 16
DROP_LAST = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 10

args = {
        'lr': 0.001,
        'weight_decay': 0.01,
        'file_name': 'S4D',
        'epochs': 20,
        'num_workers': 4,
        'batch_size': 32,
        'n_layers': 4,
        'd_model': 128,
        'dropout': 0.1,
        "prenorm": True,
        "resume": False
    }


class MyDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, seed=42):
        self.X = X
        self.y = y
        self.seed = seed
        np.random.seed(self.seed)
        self.indices = np.random.permutation(len(self.X))

    def __getitem__(self, index):
        # Get the input feature and target label for the given index
        idx = self.indices[index]
        x = self.X[idx].astype(np.float32)
        # x = x.transpose(-1,-2)

        label = self.y[idx].astype(np.float32)
        # Convert to PyTorch tensor and return
        return torch.tensor(x), torch.tensor(label)

    def __len__(self):
        # Return the number of samples in the dataset
        return len(self.X)

class S4Model(nn.Module):
    def __init__(
        self,
        d_input,
        d_output=10,
        d_model=256,
        n_layers=4,
        dropout=0.2,
        prenorm=False,
    ):
        super().__init__()

        self.prenorm = prenorm

        # Linear encoder (d_input = 1 for grayscale and 3 for RGB)
        self.encoder = nn.Linear(d_input, d_model)

        # Stack S4 layers as residual blocks
        self.s4_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        for _ in range(n_layers):
            self.s4_layers.append(
                S4D(d_model, dropout=dropout, transposed=True, lr=min(0.001, args["lr"]))
            )
            self.norms.append(nn.LayerNorm(d_model))
            self.dropouts.append(dropout_fn(dropout))

        self.decoder = nn.Linear(d_model, d_output)

    def forward(self, x):
        """
        Input x is shape (B, L, d_input)
        """
        x = self.encoder(x)  # (B, L, d_input) -> (B, L, d_model)
        x = x.transpose(-1, -2)  # (B, L, d_model) -> (B, d_model, L)

        for layer, norm, dropout in zip(self.s4_layers, self.norms, self.dropouts):
            # Each iteration of this loop will map (B, d_model, L) -> (B, d_model, L)

            z = x
            if self.prenorm:
                # Prenorm
                z = norm(z.transpose(-1, -2)).transpose(-1, -2)

            # Apply S4 block: we ignore the state input and output
            z, _ = layer(z)

            # Dropout on the output of the S4 block
            z = dropout(z)

            # Residual connection
            x = z + x

            if not self.prenorm:
                # Postnorm
                x = norm(x.transpose(-1, -2)).transpose(-1, -2)

        x = x.transpose(-1, -2)

        # Pooling: average pooling over the sequence length
        x = x.mean(dim=1)
        # Decode the outputs
        x = self.decoder(x)  # (B, d_model) -> (B, d_output)
        return x

def setup_optimizer(model, lr, weight_decay, epochs):
    """
    S4 requires a specific optimizer setup.

    The S4 layer (A, B, C, dt) parameters typically
    require a smaller learning rate (typically 0.001), with no weight decay.

    The rest of the model can be trained with a higher learning rate (e.g. 0.004, 0.01)
    and weight decay (if desired).
    """
    # All parameters in the model
    all_parameters = list(model.parameters())

    # General parameters don't contain the special _optim key
    params = [p for p in all_parameters if not hasattr(p, "_optim")]

    # Create an optimizer with the general parameters
    optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    # Add parameters with special hyperparameters
    hps = [getattr(p, "_optim") for p in all_parameters if hasattr(p, "_optim")]
    hps = [
        dict(s) for s in sorted(list(dict.fromkeys(frozenset(hp.items()) for hp in hps)))
    ]  # Unique dicts
    for hp in hps:
        params = [p for p in all_parameters if getattr(p, "_optim", None) == hp]
        optimizer.add_param_group(
            {"params": params, **hp}
        )

    # Create a lr scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    # Print optimizer info
    keys = sorted(set([k for hp in hps for k in hp.keys()]))
    for i, g in enumerate(optimizer.param_groups):
        group_hps = {k: g.get(k, None) for k in keys}
        print(' | '.join([
            f"Optimizer group {i}",
            f"{len(g['params'])} tensors",
        ] + [f"{k} {v}" for k, v in group_hps.items()]))

    return optimizer, scheduler


def train():
    model.train()
    train_loss = 0.0

    running_correct = 0
    running_total = 0

    all_targets = []
    all_preds = []
    all_probs = []

    pbar = tqdm(train_loader, desc="Train")

    for inputs, targets in pbar:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)               # (B, C)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        probs = torch.softmax(outputs, dim=1)  # (B, C)
        preds = torch.argmax(probs, dim=1)     # (B,)

        running_correct += (preds == targets).sum().item()
        running_total += targets.size(0)
        running_acc = running_correct / running_total

        all_targets.append(targets.detach().cpu().numpy())
        all_preds.append(preds.detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())

        pbar.set_postfix(
            loss=train_loss / (pbar.n + 1),
            acc=f"{100.0 * running_acc:.2f}%"
        )

    # ---- epoch-level metrics ----
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    average_train_loss = train_loss / len(train_loader)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    if len(np.unique(y_true)) > 1:
        auroc = roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            average="weighted"
        )
    else:
        auroc = np.nan

    # ---- record epoch metrics ----
    loss_train_epoch.append(average_train_loss)
    accuracy_list_train_epoch.append(accuracy)
    precision_list_train_epoch.append(precision)
    recall_list_train_epoch.append(recall)
    auroc_list_train_epoch.append(auroc)

    print(
        f"[TRAIN] "
        f"Loss: {average_train_loss:.4f} | "
        f"Acc: {accuracy * 100:.2f}% | "
        f"Prec(w): {precision:.4f} | "
        f"Recall(w): {recall:.4f} | "
        f"F1(w): {f1:.4f} | "
        f"AUROC(w): {auroc:.4f}"
    )

def eval(epoch, dataloader, checkpoint=False):
    global best_acc

    model.eval()
    eval_loss = 0.0

    all_targets = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f"Eval Epoch {epoch}")
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)              # (B, C)
            loss = criterion(outputs, targets)

            eval_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)   # (B, C)
            preds = torch.argmax(probs, dim=1)      # (B,)

            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

            pbar.set_postfix(loss=eval_loss / (pbar.n + 1))

    # ---- epoch-level aggregation ----
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    average_eval_loss = eval_loss / len(dataloader)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # Proper multiclass AUROC
    if len(np.unique(y_true)) > 1:
        auroc = roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            average="weighted"
        )
    else:
        auroc = np.nan

    # ---- record epoch metrics ----
    loss_eval_epoch.append(average_eval_loss)
    accuracy_list_eval_epoch.append(accuracy)
    precision_list_eval_epoch.append(precision)
    recall_list_eval_epoch.append(recall)
    auroc_list_eval_epoch.append(auroc)

    print(
        f"[EVAL] "
        f"Loss: {average_eval_loss:.4f} | "
        f"Acc: {accuracy * 100:.2f}% | "
        f"Prec(w): {precision:.4f} | "
        f"Recall(w): {recall:.4f} | "
        f"F1(w): {f1:.4f} | "
        f"AUROC(w): {auroc:.4f}"
    )

    # ---- checkpointing ----
    if checkpoint:
        acc_pct = 100.0 * accuracy
        if acc_pct > best_acc:
            best_acc = acc_pct

            state = {
                "model": model.state_dict(),
                "acc": acc_pct,
                "epoch": epoch,
            }

            directory_path = f"./checkpoint/{args.file_name}"
            os.makedirs(directory_path, exist_ok=True)

            torch.save(
                state,
                f"{directory_path}/ckpt_{args.n_layers}.pth"
            )

    return accuracy

if __name__ == "__main__":
    set_seed(SEED)

    # Read the data
    X, y = read_data(path=PATH)
   
    all_indices = list(range(len(X)))
    all_labels = y  # label_idx for each sample

    # First split: train+val (90%) vs test (10%)
    trainval_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.1,
        random_state=10,
        stratify=all_labels
    )

    trainval_labels = [all_labels[i] for i in trainval_indices]

    # Second split: train (90% of trainval) vs val (10% of trainval)
    train_indices, val_indices = train_test_split(
        trainval_indices,
        test_size=0.1,
        random_state=10,
        stratify=trainval_labels
    )

    # Create datasets
    train_ds = TensorDataset(torch.Tensor(X[train_indices]), torch.Tensor(y[train_indices]))
    val_ds = TensorDataset(torch.Tensor(X[val_indices]), torch.Tensor(y[val_indices]))
    test_ds = TensorDataset(torch.Tensor(X[test_indices]), torch.Tensor(y[test_indices]))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Total records: {len(X)}")

    device =  torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    d_input = 12
    d_output = 11

    # Model
    print('==> Building model..')
    model = S4Model(
        d_input=12,
        d_output=d_output,
        d_model=args["d_model"],
        n_layers=args["n_layers"],
        dropout=args["dropout"],
        prenorm=args["prenorm"],
    )

    model = model.to(device)
    if device == 'cuda':
        cudnn.benchmark = True

    summary(model=model, input_data=(5000, 12))

    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = setup_optimizer(
        model, lr=args["lr"], weight_decay=args["weight_decay"], epochs=args["epochs"]
    )

    precision_list_train_epoch = []
    recall_list_train_epoch = []
    specificity_list_train_epoch = []
    accuracy_list_train_epoch = []
    loss_train_epoch =[]
    auroc_list_train_epoch = []

    precision_list_eval_epoch = []
    recall_list_eval_epoch = []
    specificity_list_eval_epoch = []
    accuracy_list_eval_epoch = []
    loss_eval_epoch =[]
    auroc_list_eval_epoch = []

    pbar = tqdm(range(0, 20))
    for epoch in pbar:
        if epoch == 0:
            pbar.set_description('Epoch: %d' % (epoch))
        else:
            pbar.set_description('Epoch: %d | Val acc: %1.3f' % (epoch, val_acc))
        train()
        val_acc = eval(epoch, val_loader, checkpoint=False)
        scheduler.step()
        print(f"Epoch {epoch} learning rate: {scheduler.get_last_lr()}")

    eval(epoch, test_loader)
    torch.save(model.state_dict(), "model_pths/s4.pth")