from utils.data_preprocessing import denoise
from utils.beats_extraction import extract_beats_multi_lead
import os
import numpy as np
import pandas as pd
import h5py

DATA_PATH = "data"
SAVE_DIR = os.path.join(DATA_PATH, "npy")
SAMPLING_RATE = 500
PRE_PEAK_SAMPLES = 99
POST_PEAK_SAMPLES = 201

"""
Input: directory path
Output: 
    X: ECG signals (as pytorch tensor)
    y: class labels (as pytorch tensor)
"""

def read_data_npy(path, save_dir):
    print("Reading data...")
    # load metadata, which contains ECG record info
    metadata = pd.read_csv(os.path.join(path, "metadata.csv"))
    # mapping from codes to medical categories
    codes = pd.read_csv(os.path.join(path, "code.csv"))
    # raw medical code conversion to class labels
    code_mappings = dict(zip(codes['Code'].astype(str), codes['Category']))

    # removal of multi-label records (since single-label only expected)
    metadata = metadata[~metadata['AHA_Code'].str.contains(";")]
    metadata['AHA_Code'] = metadata['AHA_Code'].str.split("+").str[0]
    metadata['AHA_Code_Mapped'] = metadata['AHA_Code'].map(code_mappings)

    # dict to hold datasets by class
    class_data = {}

    # loop through each ECG signal
    for data in metadata.itertuples():

        label = data.AHA_Code_Mapped

        # access data/records for each sample xyz.h5
        ecg_data_path = os.path.join(path, "records", data.ECG_ID + ".h5")

        with h5py.File(ecg_data_path, 'r') as f:
            ecg = f['ecg'][:]

        # limit signal length to 500hz 10s
        ecg = ecg[:, :5000]

        # denoising
        denoised_ecg = np.array([denoise(lead) for lead in ecg])

        # beat extraction
        beats = extract_beats_multi_lead(
            denoised_ecg,
            fs=SAMPLING_RATE,
            pre_samples=PRE_PEAK_SAMPLES,
            post_samples=POST_PEAK_SAMPLES,
        )

        if beats is None:
            continue

        record = {
            "ecg_id": data.ECG_ID,
            "ecg": denoised_ecg,
            "beats": beats,
            "label": label
        }

        if label not in class_data:
            class_data[label] = []

        class_data[label].append(record)

    os.makedirs(save_dir, exist_ok=True) # create dir

    # save one npy per class
    for label, records in class_data.items(): # pull label, records from dict

        class_dir = os.path.join(save_dir, label)
        os.makedirs(class_dir, exist_ok=True)

        records = np.array(records, dtype=object)

        filename = os.path.join(class_dir, f"{label}.npy")

        np.save(filename, records, allow_pickle=True)

        print(f"Saved {len(records)} records to {filename}")

if __name__ == "__main__":
    read_data_npy(DATA_PATH, SAVE_DIR)