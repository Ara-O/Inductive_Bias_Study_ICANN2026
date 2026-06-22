import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from utils.data_preprocessing import read_data_segment_beats
from utils.data_management import ECGSegmentDataset, make_loader
from torch.utils.data import Subset
from torchinfo import summary
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, f1_score
from sklearn.model_selection import train_test_split
from utils.set_seed import set_seed

# Config
PATH = r"C:\Users\oladipea.ECECS\Documents\Interpretability_Analysis_ICANN26\data"
SAMPLING_RATE = 500
PRE_PEAK_SAMPLES = 99
POST_PEAK_SAMPLES = 201
NUM_CLASSES = 11
SEGMENT_LENGTH = PRE_PEAK_SAMPLES + POST_PEAK_SAMPLES  # 300
BATCH_SIZE = 16
DROP_LAST = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 10

set_seed(SEED)

# The actual model code
class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Split out_channels into three paths
        c = out_channels // 3
        self.branch1 = nn.Conv1d(in_channels, c, kernel_size=7, padding=7)
        self.branch2 = nn.Conv1d(in_channels, c, kernel_size=15, padding=15)
        self.branch3 = nn.Conv1d(in_channels, out_channels - 2*c, kernel_size=61)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out = torch.cat([x1, x2, x3], dim=1)
        return F.relu(self.bn(out))
    
class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=8):
        super().__init__()
        mid = max(1, channels // ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=True),
            nn.ReLU(),
            nn.Linear(mid, channels, bias=True)
        )

    def forward(self, x):
        # x: (B, C, L)
        avg_pool = torch.mean(x, dim=2)           # (B, C)
        max_pool, _ = torch.max(x, dim=2)         # (B, C)
        avg_out = self.mlp(avg_pool)              # (B, C)
        max_out = self.mlp(max_pool)              # (B, C)
        att = torch.sigmoid(avg_out + max_out)    # (B, C)
        att = att.unsqueeze(2)                    # (B, C, 1)
        return x * att                             # broadcast multiply -> (B, C, L)

class SegmentAttention(nn.Module):
    def __init__(self, input_dim, units):
        super().__init__()
        self.linear = nn.Linear(input_dim, units, bias=True) 
        # u vector for scoring
        self.u = nn.Parameter(torch.randn(units))

    def forward(self, inputs):
        # inputs: (B, T, D)
        v = torch.tanh(self.linear(inputs))           # (B, T, units)
        # score each time step
        vu = torch.matmul(v, self.u)                  # (B, T)
        alphas = F.softmax(vu, dim=1)                 # softmax over time dimension
        output = torch.sum(inputs * alphas.unsqueeze(-1), dim=1)  # (B, D)
        return output, alphas

class TimeDistributedSegmentAttention(nn.Module):
    def __init__(self, input_dim, units):
        super().__init__()
        self.segment_attention = SegmentAttention(input_dim, units)

    def forward(self, inputs):
        # inputs: (B, S, T, D)
        B, S, T, D = inputs.shape
        flat = inputs.view(B * S, T, D)                       # (B*S, T, D)
        outputs, alphas = self.segment_attention(flat)        # (B*S, D), (B*S, T)
        outputs = outputs.view(B, S, D)                       # (B, S, D)
        alphas = alphas.view(B, S, T)                         # (B, S, T)
        return outputs, alphas

class HANWithAttention(nn.Module):
    def __init__(
        self,
        num_classes,
        conv_channels=128,
        segment_hidden=256,
        sequence_hidden=512,
        fc_hidden=512,
        dropout=0.4,
    ):
        super().__init__()

        # 1D conv over 12 leads
        self.conv1d = nn.Conv1d(12, conv_channels, kernel_size=25, padding=12)
        self.channel_attention = ChannelAttention(conv_channels, ratio=8)
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Beat-level LSTM
        self.lstm_segment = nn.LSTM(
            input_size=conv_channels,
            hidden_size=segment_hidden,
            batch_first=True
        )
        self.time_distributed_attention = TimeDistributedSegmentAttention(
            segment_hidden,
            segment_hidden
        )

        # Sequence-level LSTM
        self.lstm_sequence = nn.LSTM(
            input_size=segment_hidden + 1,
            hidden_size=sequence_hidden,
            batch_first=True
        )
        self.final_attention = SegmentAttention(sequence_hidden, sequence_hidden)

        self.fc = nn.Linear(sequence_hidden, fc_hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(fc_hidden, num_classes)

    def forward(self, x, rr_intervals):
        logits, _, _ = self.forward_with_attention(x, rr_intervals)
        return logits

    def forward_with_attention(self, x, rr_intervals):
        # x: (B, S, T, C) = (batch, beats, time, leads)
        B, S, T, C = x.shape

        # process beats individually: (B*S, C, T)
        x = x.view(B * S, T, C).permute(0, 2, 1)

        conv = self.conv1d(x)
        att  = self.channel_attention(conv)
        pooled = self.pool(att).permute(0, 2, 1)     # (B*S, T2, conv_channels)

        seg_out, _ = self.lstm_segment(pooled)       # (B*S, T2, segment_hidden)

        # regroup beats: (B, S, T2, segment_hidden)
        seg_out = seg_out.view(B, S, seg_out.shape[1], seg_out.shape[2])

        # TimeDistributed attention over each beat
        seg_feats, seg_alphas = self.time_distributed_attention(seg_out)  # (B,S,segment_hidden)

        # adding how much time passed since the previous beat
        combined_feats = torch.cat([seg_feats, rr_intervals], dim=-1)
        
        # Sequence-level LSTM over beats
        seq_out, _ = self.lstm_sequence(combined_feats)                        # (B,S,sequence_hidden)
        final_vec, final_alphas = self.final_attention(seq_out)           # (B,sequence_hidden), (B,S)

        x = F.relu(self.fc(final_vec))
        x = self.dropout(x)
        logits = self.classifier(x)                                       # (B,C)
        return logits, final_alphas, seg_alphas

def evaluate_metrics(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            inputs = batch["signal"].to(device)
            labels = batch["label"].to(device)
            rr_intervals = batch["rr_intervals"].to(device)
            
            outputs = model(inputs, rr_intervals)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)

            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()
            labels = labels.cpu().numpy()

            all_labels.extend(labels)
            all_preds.extend(preds)
            all_probs.extend(probs)

    avg_loss = running_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    try:
      y_true = np.eye(NUM_CLASSES)[all_labels]
      y_score = np.array(all_probs)

      auc_list = []
      for i in range(NUM_CLASSES):
          if np.any(y_true[:, i]):  # class i exists
              auc_list.append(roc_auc_score(y_true[:, i], y_score[:, i]))
      if auc_list:
          auc = np.mean(auc_list)
      else:
          auc = float("nan")
    except ValueError:
        auc = float("nan")

    return avg_loss, acc, precision, recall, auc, f1

def train(model, train_loader, val_loader, optimizer, criterion, device,
          epochs, scheduler=None):
    model.to(device)
    history = {
        "train_loss": [], "train_acc": [], "train_f1": [], "train_precision": [], "train_recall": [], "train_auc": [],
        "val_loss": [],   "val_acc": [],   "val_f1": [],   "val_precision": [],   "val_recall": [], "val_auc": []
    }

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        all_preds = []
        all_probs = []
        all_labels = []
        steps = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in loop:
            inputs = batch["signal"].to(device)
            labels = batch["label"].to(device)
            rr_intervals = batch["rr_intervals"].to(device)

            optimizer.zero_grad()
            outputs = model(inputs, rr_intervals)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
            correct += (preds == labels).sum().item()
            total += batch_size

            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

            steps += 1
            loop.set_postfix(loss=f"{loss.item():.4f}", acc=f"{(correct/total):.4f}")

        if scheduler is not None:
            try:
                scheduler.step()
            except Exception:
                pass

        if total == 0:
            epoch_loss = float("nan")
            epoch_acc = float("nan")
            epoch_precision = epoch_recall = epoch_f1 = float("nan")
        else:
            epoch_loss = running_loss / total
            epoch_acc = correct / total
            epoch_precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
            epoch_recall = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
            epoch_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
            try:
              y_true = np.eye(NUM_CLASSES)[all_labels]
              y_score = np.array(all_probs)

              auc_list = []
              for i in range(NUM_CLASSES):
                  if np.any(y_true[:, i]):
                      auc_list.append(roc_auc_score(y_true[:, i], y_score[:, i]))
              if auc_list:
                  auc = np.mean(auc_list)
              else:
                  auc = float("nan")
            except ValueError:
                auc = float("nan")

        # append train history
        history["train_loss"].append(epoch_loss)
        history["train_auc"].append(auc)
        history["train_acc"].append(epoch_acc)
        history["train_precision"].append(epoch_precision)
        history["train_recall"].append(epoch_recall)
        history["train_f1"].append(epoch_f1)

        print(f"Epoch {epoch}/{epochs}  train_loss: {epoch_loss:.4f}  train_acc: {epoch_acc:.4f}  train_f1: {epoch_f1:.4f}")

        # Validation
        if val_loader is not None:
            vloss, vacc, vprecision, vrecall, vauc, vf1 = evaluate_metrics(model, val_loader, criterion, device)
            history["val_loss"].append(vloss)
            history["val_acc"].append(vacc)
            history["val_auc"].append(vauc)
            history["val_f1"].append(vf1)
            history["val_precision"].append(vprecision)
            history["val_recall"].append(vrecall)

            tqdm.write(
                f"Epoch {epoch}  train_loss {epoch_loss:.4f} | val_loss {vloss:.4f} | "
                f"val_f1 {vf1:.4f} | val_precision {vprecision:.4f} | val_recall {vrecall:.4f} | val_auc {vauc:.4f}"
            )
        else:
            # keep consistent history lengths
            history["val_loss"].append(None)
            history["val_auc"].append(None)
            history["val_acc"].append(None)
            history["val_f1"].append(None)
            history["val_precision"].append(None)
            history["val_recall"].append(None)

    return history

if __name__ == "__main__":
    # Read the data
    data = read_data_segment_beats(path=PATH, sampling_rate=SAMPLING_RATE, pre_peak_samples=PRE_PEAK_SAMPLES, post_peak_samples=POST_PEAK_SAMPLES)
    print(f"Total records: {len(data)}")

    # Instantiate dataset
    ds = ECGSegmentDataset(data)

    # Split indices
    all_indices = list(range(len(ds)))
    all_labels = [data[i][1] for i in all_indices]  # label_idx for each sample

    # First split: train+val vs test (stratified)
    trainval_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.1,
        random_state=SEED,
        stratify=all_labels 
    )

    # Extract labels for the trainval subset
    trainval_labels = [all_labels[i] for i in trainval_indices]

    # Second split: train vs val (stratified)
    train_indices, val_indices = train_test_split(
        trainval_indices,
        test_size=0.1,
        random_state=SEED,
        stratify=trainval_labels 
    )

    # Create subsets
    train_ds = Subset(ds, train_indices)
    val_ds   = Subset(ds, val_indices)
    test_ds  = Subset(ds, test_indices)

    # Make loader helper
    train_loader = make_loader(ds, train_ds, batch_size=BATCH_SIZE)
    val_loader   = make_loader(ds, val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = make_loader(ds, test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = HANWithAttention(num_classes=11,
                            conv_channels=128,
                            segment_hidden=128,
                            sequence_hidden=512,
                            fc_hidden=512,
                            dropout=0.3).to(device=DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=9e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    train(model, train_loader, val_loader, optimizer, criterion, DEVICE, 25, scheduler)

    # Evaluate on test set
    loss, acc, precision, recall, auc, f1 = evaluate_metrics(model, test_loader, criterion, DEVICE)
    tqdm.write(f"test_loss {loss:.4f} | test_f1 {f1:.4f} | test_precision {precision:.4f} | test_recall {recall:.4f} | test_auc {auc:.4f}"
                )
    torch.save(model.state_dict(), "model_pths/han_updated.pth")