from torch.utils.data import Dataset, DataLoader, Sampler
import random
import numpy as np
from typing import List
import math
import torch
from collections import defaultdict

class LengthBucketBatchSampler(Sampler):
    def __init__(self,
                 lengths: List[int],
                 batch_size: int,
                 shuffle: bool = True,
                 drop_last: bool = False):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last

        # Build mapping length_key -> list of indices
        self._buckets = defaultdict(list)
        for idx, L in enumerate(self.lengths):
            key = int(L)
            self._buckets[key].append(idx)

        # Convert to normal dict for iteration; keep keys list stable
        self.bucket_keys = list(self._buckets.keys())

    def __iter__(self):
      # For each epoch, build batches from buckets.
      batches = []
      for key in self.bucket_keys:
          idxs = list(self._buckets[key])
          if len(idxs) < self.batch_size:
              # skip this bucket entirely
              continue
          if self.shuffle:
              random.shuffle(idxs)
          # chunk into batches
          for i in range(0, len(idxs), self.batch_size):
              batch = idxs[i:i + self.batch_size]
              if len(batch) < self.batch_size and self.drop_last:
                  continue
              batches.append(batch)

      if self.shuffle:
          random.shuffle(batches)

      for batch in batches:
          yield batch

    def __len__(self):
      total = 0
      for key in self.bucket_keys:
          n = len(self._buckets[key])
          if n < self.batch_size:
              continue  # Skip small buckets like in __iter__
          if self.drop_last:
              total += n // self.batch_size
          else:
              total += math.ceil(n / self.batch_size)
      return total
     
class ECGSegmentDataset(Dataset):
    def __init__(self, data_list):
        # data_list: list of (beats_array (S, T, C), label_idx)
        self.data = data_list
        self.num_beats = [int(x[0].shape[0]) for x in data_list]
 
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sig, label, rr = self.data[idx]
        
        sig_t = torch.as_tensor(sig, dtype=torch.float32)  # (S, T, C)
        rr_t = torch.as_tensor(rr, dtype=torch.float32).unsqueeze(-1) # (S, 1)
        
        return {
            "signal": sig_t, 
            "rr_intervals": rr_t, 
            "label": int(label), 
            "num_beats": int(sig_t.shape[0])
        }

def collate_by_num_beats(batch):
    s_vals = [item["num_beats"] for item in batch]
    if not all(s == s_vals[0] for s in s_vals):
        raise ValueError("collate_by_num_beats received mixed num_beats in a batch")
    
    signals = torch.stack([item["signal"] for item in batch], dim=0)       # (B, S, T, C)
    rr_ints = torch.stack([item["rr_intervals"] for item in batch], dim=0) # (B, S, 1)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    
    return {
        "signal": signals, 
        "rr_intervals": rr_ints,
        "label": labels, 
        "num_beats": torch.tensor(s_vals, dtype=torch.long)
    }

def make_loader(ds, subset_ds, batch_size=16, drop_last=True, shuffle=True):
    subset_indices = subset_ds.indices
    lengths = [ds.num_beats[i] for i in subset_indices]

    # Define the sampler based on the lengths of the samplesin this batch
    sampler = LengthBucketBatchSampler(
        lengths=lengths,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last
    )

    loader = DataLoader(
        subset_ds,
        batch_sampler=sampler,
        collate_fn=collate_by_num_beats,
        num_workers=0,
        pin_memory=True
    )
    return loader
