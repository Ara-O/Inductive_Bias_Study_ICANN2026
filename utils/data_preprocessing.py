import numpy as np
import pandas as pd
import torch
import os
import h5py
from joblib import Parallel, delayed
import pywt
import multiprocessing as mp
from utils.beats_extraction import extract_beats_multi_lead, extract_rr_beats_multi_lead

def denoise(data):
    # wavelet transform
    coeffs = pywt.wavedec(data=data, wavelet='db5', level=9)
    cA9, cD9, cD8, cD7, cD6, cD5, cD4, cD3, cD2, cD1 = coeffs

    # Threshold denoising
    threshold = (np.median(np.abs(cD1)) / 0.6745) * (np.sqrt(2 * np.log(len(cD1))))
    cD1.fill(0)
    cD2.fill(0)
    for i in range(1, len(coeffs) - 2):
        coeffs[i] = pywt.threshold(coeffs[i], threshold)

    # Inverse wavelet transform to obtain the denoised signal
    rdata = pywt.waverec(coeffs=coeffs, wavelet='db5')
    return rdata


def read_data_segment_beats(path, sampling_rate, pre_peak_samples, post_peak_samples):
    metadata = pd.read_csv(os.path.join(path, "metadata.csv"))
    codes = pd.read_csv(os.path.join(path, "code.csv"))
    code_mappings = dict(zip(codes['Code'].astype(str), codes['Category']))

    metadata = metadata[~metadata['AHA_Code'].str.contains(";")]
    metadata['AHA_Code'] = metadata['AHA_Code'].str.split("+").str[0]
    metadata['AHA_Code_Mapped'] = metadata['AHA_Code'].map(code_mappings)

    unique_labels = sorted(metadata['AHA_Code_Mapped'].dropna().unique())
    label2idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    num_classes = len(unique_labels)

    print("num_classes:", num_classes, "labels:", unique_labels)

    def process_row(row):
        ecg_data_path = os.path.join(path, "records", row.ECG_ID + ".h5")
        if not os.path.exists(ecg_data_path):
            return None

        label = row.AHA_Code_Mapped
        if pd.isna(label) or label not in label2idx:
            return None

        try:
            with h5py.File(ecg_data_path, 'r') as f:
                ecg = np.array(f['ecg'])
        except Exception as e:
            return None

        beats, rr_intervals = extract_beats_multi_lead(
            ecg,
            fs=sampling_rate,
            pre_samples=pre_peak_samples,
            post_samples=post_peak_samples,
            denoise_fn=denoise
        )

        if beats is None:
            return None

        # Store as (beats, label, rr_intervals)
        return (beats.astype(np.float32), label2idx[label], rr_intervals.astype(np.float32))

    # Use all physical cores by default
    n_jobs = max(1, mp.cpu_count() - 1)

    results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        verbose=10
    )(
        delayed(process_row)(row)
        for row in metadata.itertuples(index=False)
    )

    data_list = [r for r in results if r is not None]

    return data_list


def read_data_segment_beats_rr(path, sampling_rate):
    metadata = pd.read_csv(os.path.join(path, "metadata.csv"))
    codes = pd.read_csv(os.path.join(path, "code.csv"))
    code_mappings = dict(zip(codes['Code'].astype(str), codes['Category']))

    metadata = metadata[~metadata['AHA_Code'].str.contains(";")]
    metadata['AHA_Code'] = metadata['AHA_Code'].str.split("+").str[0]
    metadata['AHA_Code_Mapped'] = metadata['AHA_Code'].map(code_mappings)

    unique_labels = sorted(metadata['AHA_Code_Mapped'].dropna().unique())
    label2idx = {lbl: i for i, lbl in enumerate(unique_labels)}
    num_classes = len(unique_labels)

    print("num_classes:", num_classes, "labels:", unique_labels)

    def process_row(row):
        ecg_data_path = os.path.join(path, "records", row.ECG_ID + ".h5")
        if not os.path.exists(ecg_data_path):
            return None
        try:
            with h5py.File(ecg_data_path, 'r') as f:
                ecg = np.array(f['ecg'])
        except Exception as e:
            print("error reading", ecg_data_path, e)
            return None

        beats = extract_rr_beats_multi_lead(ecg, fs=sampling_rate, denoise_fn=denoise)
        if beats is None:
            return None

        label = row.AHA_Code_Mapped
        if pd.isna(label):
            return None
        if label not in label2idx:
            return None

        return ((beats, label2idx[label]))

    # Use all physical cores by default
    n_jobs = max(1, mp.cpu_count() - 1)

    results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        verbose=10
    )(
        delayed(process_row)(row)
        for row in metadata.itertuples(index=False)
    )

    data_list = [r for r in results if r is not None]
    return data_list


def read_data(path):
    print("Reading data...")
    metadata = pd.read_csv(os.path.join(path, "metadata.csv"))
    codes = pd.read_csv(os.path.join(path, "code.csv"))
    code_mappings = dict(zip(codes['Code'].astype(str), codes['Category']))

    metadata = metadata[~metadata['AHA_Code'].str.contains(";")]
    metadata['AHA_Code'] = metadata['AHA_Code'].str.split("+").str[0]
    metadata['AHA_Code_Mapped'] = metadata['AHA_Code'].map(code_mappings)

    X = []
    Y = []

    for data in metadata.itertuples():
        ecg_data_path = os.path.join(path, "records", data.ECG_ID + ".h5")

        ecg_data = h5py.File(ecg_data_path)

        ecg = ecg_data['ecg']

        ecg = ecg[:, :5000]

        denoised_ecg = np.array([denoise(lead) for lead in ecg])

        X.append(np.array(denoised_ecg))
        Y.append(data.AHA_Code_Mapped)

    X = np.array(X)
    X = X.transpose(0, 2, 1)
    X = torch.tensor(X, dtype=torch.float32)
    y = pd.get_dummies(Y, dtype=int).to_numpy()
    y = torch.tensor(np.array(y).argmax(axis=1), dtype=torch.long) 
    return X, y