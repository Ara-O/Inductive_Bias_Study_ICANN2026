import torch
import numpy as np
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients
import torch.nn.functional as F
import pandas as pd

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

def run_ig(model, x, y_true_description, y_true, baseline='zero', full=None, r_peaks=None, pre_samples=99, post_samples=201, window_size=50):
    # set_seed(10)
    is_4d = len(x.shape) == 4
    if is_4d:
        model.train()
    else: 
        model.eval()
        
    device = x.device

    # Model wrapper
    def model_forward(input_tensor):
        return model(input_tensor)

    # Predict class
    with torch.no_grad():
        y_pred = torch.argmax(model_forward(x), dim=1).item()

    # Baseline
    if baseline == 'zero':
        baselines = torch.zeros_like(x)
    elif baseline == 'noise':
        baselines = torch.randn_like(x) * 0.01
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    # Compute Integrated Gradients
    ig = IntegratedGradients(model_forward)
    print("Computing Integrated Gradients attributions...")
    attributions, _ = ig.attribute(
        inputs=x,
        baselines=baselines,
        target=y_pred,
        return_convergence_delta=True
    )

    # Plotting
    lead_idx = 1  # Lead II

    if is_4d and full is not None and r_peaks is not None:
        full_len = full.shape[2]
        attr_full = np.zeros(full_len)
        ecg_full = full[0, lead_idx, :].cpu().detach().numpy()

        beat_len = x.shape[2]
        for i, peak in enumerate(r_peaks):
            start = max(0, peak - pre_samples)
            end = min(full_len, peak + post_samples)
            beat_attr = attributions[0, i, :, lead_idx].cpu().detach().numpy()

            # Interpolate to match the window
            beat_attr_interp = np.interp(np.arange(end - start),
                                        np.linspace(0, end - start, len(beat_attr)),
                                        beat_attr)
            attr_full[start:end] = beat_attr_interp

        # Aggregate over window_size samples
        attr_aggregated = aggregate_attributions(attr_full, window_size)
        
        # Expand aggregated attributions back to full resolution for plotting
        attr_expanded = np.repeat(attr_aggregated, window_size)
        # Trim to match original length
        attr_expanded = attr_expanded[:len(ecg_full)]
        
        attr_norm = attr_expanded / np.max(np.abs(attr_expanded)) if np.max(np.abs(attr_expanded)) > 0 else attr_expanded
        time_steps = np.arange(len(ecg_full))

    else:
        # Full ECG input (3D)
        if x.shape[1] == 12:  # channels-first
            ecg_full = x[0, lead_idx, :].cpu().detach().numpy()
            attr_full = attributions[0, lead_idx, :].cpu().detach().numpy()
        else:  # channels-last
            ecg_full = x[0, :, lead_idx].cpu().detach().numpy()
            attr_full = attributions[0, :, lead_idx].cpu().detach().numpy()
        
        # Aggregate over window_size samples
        attr_aggregated = aggregate_attributions(attr_full, window_size)
        
        # Expand aggregated attributions back to full resolution for plotting
        attr_expanded = np.repeat(attr_aggregated, window_size)
        # Trim to match original length
        attr_expanded = attr_expanded[:len(ecg_full)]
        
        attr_norm = attr_expanded / np.max(np.abs(attr_expanded)) if np.max(np.abs(attr_expanded)) > 0 else attr_expanded
        time_steps = np.arange(len(ecg_full))

    fig, ax = plt.subplots(figsize=(20, 6))
    ax.plot(time_steps, ecg_full, 'k-', alpha=0.6, label='ECG Signal')
    
    im = ax.pcolormesh([time_steps, time_steps],
                       [np.min(ecg_full), np.max(ecg_full)],
                       [attr_norm, attr_norm],
                       cmap='seismic',
                       alpha=0.4,
                       vmin=-1, vmax=1)
    
    plt.xlabel("Time Step (Original ECG)", fontsize=15)
    plt.ylabel("Amplitude", fontsize=15)
    plt.legend(fontsize=15)
    
    # Set tick label size
    ax.tick_params(axis='both', which='major', labelsize=15)

    # Colorbar configuration with font sizes
    cbar = plt.colorbar(im)
    cbar.set_label("Importance (Normalized)", fontsize=15)
    cbar.ax.tick_params(labelsize=15)

    ax.set_ylim(-0.2, 0.9)

    plt.tight_layout()
    plt.show()

    # Debugging stats
    print(f"Attribution Range: {attr_norm.min()} to {attr_norm.max()}")
    print(f"Mean Abs Attribution: {np.mean(np.abs(attr_norm))}")
    print(f"Number of windows: {len(attr_aggregated)}")
    print(f"Window size: {window_size} samples")
    print(f"Actual label {y_true} - {y_true_description}. Predicted {y_pred}")
    return attr_expanded


def aggregate_attributions(attr, window_size):
    n_windows = len(attr) // window_size
    # Truncate to fit complete windows
    attr_truncated = attr[:n_windows * window_size]
    # Reshape and sum over each window
    attr_reshaped = attr_truncated.reshape(n_windows, window_size)
    return np.sum(attr_reshaped, axis=1)


def aggregate_signal(signal, window_size):
    n_windows = len(signal) // window_size
    # Truncate to fit complete windows
    signal_truncated = signal[:n_windows * window_size]
    # Reshape and average over each window
    signal_reshaped = signal_truncated.reshape(n_windows, window_size)
    return np.mean(signal_reshaped, axis=1)

mapping = {
    0: 'Overall interpretation',
    1: 'Sinus node rhythms',
    2: 'Supraventricular arrhythmias',
    3: 'Supraventricular tachyarrhythmias',
    4: 'Ventricular arrhythmias',
    5: 'Atrioventricular conduction',
    6: 'Intraventricular and intra-atrial conduction',
    7: 'Axis and voltage',
    8: 'Chamber hypertrophy or enlargement',
    9: 'ST segment, T wave, and U wave',
    10: 'Myocardial infarction',
}

def run_ig_multilead(model, x, y_true_description, y_true, baseline='zero', full=None, r_peaks=None, pre_samples=99, post_samples=201, window_size=50, leads=None):
    is_4d = len(x.shape) == 4
    if is_4d:
        model.train()
    else:
        model.eval()

    n_leads = 12
    lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

    # Resolve which leads to visualize
    if leads is None:
        leads_to_plot = list(range(n_leads))
    else:
        leads_to_plot = []
        for l in leads:
            if isinstance(l, str):
                if l not in lead_names:
                    raise ValueError(f"Unknown lead name: '{l}'. Valid names: {lead_names}")
                leads_to_plot.append(lead_names.index(l))
            elif isinstance(l, int):
                if not (0 <= l < n_leads):
                    raise ValueError(f"Lead index {l} out of range (0-{n_leads - 1})")
                leads_to_plot.append(l)
            else:
                raise TypeError(f"Lead must be str or int, got {type(l)}")

    def model_forward(input_tensor):
        # batch_size = input_tensor.shape[0]
    
        # Expand the rr_intervals to match the batch size of the Integrated Gradients steps
        # # We assume rr_intervals is already (1, S, 1) or (S, 1)
        # if rr_intervals.dim() == 2: # (S, 1)
        #     rr_input = rr_intervals.unsqueeze(0).expand(batch_size, -1, -1)
        # elif rr_intervals.dim() == 3: # (1, S, 1)
        #     rr_input = rr_intervals.expand(batch_size, -1, -1)
        # else: # (S,)
        #     rr_input = rr_intervals.view(1, -1, 1).expand(batch_size, -1, -1)
        # return model(input_tensor, rr_input)
        return model(input_tensor)

    with torch.no_grad():
        y_pred = torch.argmax(model_forward(x), dim=1).item()

    if baseline == 'zero':
        baselines = torch.zeros_like(x)
    elif baseline == 'noise':
        baselines = torch.randn_like(x) * 0.01
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    ig = IntegratedGradients(model_forward)
    print("Computing Integrated Gradients attributions...")
    attributions, _ = ig.attribute(
        inputs=x,
        baselines=baselines,
        target=y_pred,
        return_convergence_delta=True
    )

    # --- Build per-lead arrays (all 12, for return value) ---
    all_ecg             = []
    all_attr_norm       = []
    all_attr_aggregated = []
    all_attr_expanded   = []

    for lead_idx in range(n_leads):
        if is_4d and full is not None and r_peaks is not None:
            full_len = full.shape[2]
            attr_full = np.zeros(full_len)
            ecg_full  = full[0, lead_idx, :].cpu().detach().numpy()

            for i, peak in enumerate(r_peaks):
                start = max(0, peak - pre_samples)
                end   = min(full_len, peak + post_samples)
                beat_attr = attributions[0, i, :, lead_idx].cpu().detach().numpy()
                beat_attr_interp = np.interp(
                    np.arange(end - start),
                    np.linspace(0, end - start, len(beat_attr)),
                    beat_attr
                )
                attr_full[start:end] = beat_attr_interp

        else:
            if x.shape[1] == 12:  # channels-first
                ecg_full  = x[0, lead_idx, :].cpu().detach().numpy()
                attr_full = attributions[0, lead_idx, :].cpu().detach().numpy()
            else:                  # channels-last
                ecg_full  = x[0, :, lead_idx].cpu().detach().numpy()
                attr_full = attributions[0, :, lead_idx].cpu().detach().numpy()

        attr_aggregated = aggregate_attributions(attr_full, window_size)
        attr_expanded   = np.repeat(attr_aggregated, window_size)[:len(ecg_full)]
        attr_norm = (attr_expanded / np.max(np.abs(attr_expanded))
                     if np.max(np.abs(attr_expanded)) > 0 else attr_expanded)

        all_ecg.append(ecg_full)
        all_attr_norm.append(attr_norm)
        all_attr_aggregated.append(attr_aggregated)
        all_attr_expanded.append(attr_expanded)

    # --- Plot selected leads, stacked with minimal whitespace ---
    n_plot = len(leads_to_plot)
    fig, axes = plt.subplots(
        n_plot, 1,
        figsize=(22, 1.6 * n_plot),   # tight per-lead height
        sharex=True,
        gridspec_kw={'hspace': 0.08}  # minimal vertical gap between subplots
    )
    if n_plot == 1:
        axes = [axes]

    for plot_idx, lead_idx in enumerate(leads_to_plot):
        ax        = axes[plot_idx]
        ecg_full  = all_ecg[lead_idx]
        attr_norm = all_attr_norm[lead_idx]
        time_steps = np.arange(len(ecg_full))

        ecg_min, ecg_max = np.min(ecg_full), np.max(ecg_full)
        if ecg_min == ecg_max:
            ecg_min -= 0.1
            ecg_max += 0.1

        # Tighten y-limits to signal range with a tiny margin
        margin = (ecg_max - ecg_min) * 0.05
        ax.set_ylim(ecg_min - margin, ecg_max + margin)

        ax.plot(time_steps, ecg_full, 'k-', alpha=0.6, linewidth=0.8)

        im = ax.pcolormesh(
            [time_steps, time_steps],
            [ecg_min - margin, ecg_max + margin],
            [attr_norm, attr_norm],
            cmap='seismic',
            alpha=0.4,
            vmin=-1, vmax=1
        )

        # Lead label inside the plot — no y-axis title wasting space
        ax.text(
            0.002, 0.5, lead_names[lead_idx],
            transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='center',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.6, ec='none')
        )

        # Minimal tick footprint
        ax.set_yticks([])
        ax.tick_params(axis='x', labelsize=13)

        # Colorbar only on last lead to save space
        if plot_idx == n_plot - 1:
            cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
            cbar.set_label('Importance', fontsize=14)
            cbar.ax.tick_params(labelsize=13)

    axes[-1].set_xlabel('Time Step', fontsize=14)

    # fig.suptitle(
    #     f'Integrated Gradients — Leads: {", ".join(lead_names[i] for i in leads_to_plot)}\n'
    #     f'True: {y_true} ({y_true_description})  |  Predicted: {y_pred} ({mapping[y_pred]})',
    #     fontsize=14, y=1.01
    # )
    plt.show()

    # Debugging stats (lead II = index 1)
    attr_norm_ii = all_attr_norm[1]
    print(f"Attribution Range (Lead II): {attr_norm_ii.min():.4f} to {attr_norm_ii.max():.4f}")
    print(f"Mean Abs Attribution (Lead II): {np.mean(np.abs(attr_norm_ii)):.4f}")
    print(f"Number of windows: {len(all_attr_aggregated[1])}")
    print(f"Window size: {window_size} samples")
    print(f"Actual label {y_true} - {y_true_description}. Predicted {y_pred}")

    return all_attr_expanded