from scipy.signal import butter, filtfilt, find_peaks
import numpy as np
from utils.r_peak_detection import detect_r_peaks
import pandas as pd

def extract_segments_around_peaks(signal, r_peaks, pre_samples, post_samples):
    segments = []

    for peak in r_peaks:
        start = max(0, peak - pre_samples)
        end = min(len(signal), peak + post_samples)

        # Only include segments with the correct length
        if end - start == pre_samples + post_samples:
            segment = signal[start:end]
            segments.append(segment)

    return segments

def extract_beats_multi_lead(ecg_signals, fs, pre_samples, post_samples, denoise_fn=None):
    ecg_signals = np.array(ecg_signals)
    if denoise_fn is not None:
        ecg_signals = np.array([denoise_fn(lead) for lead in ecg_signals])

    r_peaks = detect_r_peaks(ecg_signals, fs)
    if len(r_peaks) == 0:
        return None, None

    # np.diff gives intervals between peaks. 
    # If peaks are [500, 1200, 1900], diff is [700, 700] (length N-1)
    rr_intervals = np.diff(r_peaks) / fs  # Convert to seconds
    
    # We need an RR value for EVERY beat (length N) to match the LSTM input.
    # pad the first beat with the average RR
    if len(rr_intervals) > 0:
        mean_rr = np.mean(rr_intervals)
        rr_intervals = np.insert(rr_intervals, 0, mean_rr)
    else:
        rr_intervals = np.array([0.0]) # Fallback for single beat

    # Extract segments
    all_lead_segments = []
    for lead_signal in ecg_signals:
        segments = extract_segments_around_peaks(lead_signal, r_peaks, pre_samples, post_samples)
        all_lead_segments.append(segments)

    min_segments = min(len(segments) for segments in all_lead_segments)
    if min_segments == 0:
        return None, None

    # Align RR intervals with the number of segments actually extracted
    rr_intervals = rr_intervals[:min_segments]

    beats_arr = np.stack([
        np.stack(segments[:min_segments], axis=0)
        for segments in all_lead_segments
    ], axis=-1)

    return beats_arr.astype(np.float32), rr_intervals.astype(np.float32)


def extract_rr_beats_multi_lead(ecg_signals, fs, denoise_fn=None,
                                min_rr_ms=300, max_rr_ms=1500, min_beats=2):
    ecg_signals = np.array(ecg_signals)

    if denoise_fn is not None:
        ecg_signals = np.array([denoise_fn(lead) for lead in ecg_signals])

    r_peaks = detect_r_peaks(ecg_signals, fs) 
    if len(r_peaks) < min_beats:
        return None
    
    rr_samples = np.diff(r_peaks)
    rr_ms = (rr_samples / fs) * 1000.0
    valid = (rr_ms >= min_rr_ms) & (rr_ms <= max_rr_ms)
    if valid.sum() == 0:
        return None

    beats = []
    for i in range(len(r_peaks) - 1):
        if not valid[i]:
            continue
        start = r_peaks[i]
        end   = r_peaks[i+1]
        seg = ecg_signals[:, start:end].T              
        if np.isnan(seg).any():
            continue
        if seg.shape[0] == 0:
            continue

        if seg.shape[0] > 0:
            beats.append(seg.astype(np.float32))

    if len(beats) == 0:
        return None
    return beats 
     