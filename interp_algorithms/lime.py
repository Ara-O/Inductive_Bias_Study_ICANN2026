import torch
import numpy as np
import matplotlib.pyplot as plt
from captum.attr import Lime
import torch.nn.functional as F

import pandas as pd
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

def run_lime(model, x, y_true_description, y_true, baseline='zero', full=None, r_peaks=None, pre_samples=99, post_samples=201):
    is_4d = len(x.shape) == 4

    # Feature mask
    feature_mask = torch.zeros_like(x, dtype=torch.long)
    feature_count = 0

    if is_4d:
        B, n_beats, n_time, n_channels = x.shape
        chunks_per_beat = 6
        chunk_len = n_time // chunks_per_beat
        for b in range(n_beats):
            for i in range(chunks_per_beat):
                t_start = i * chunk_len
                t_end = min((i + 1) * chunk_len, n_time)
                feature_mask[:, b, t_start:t_end, :] = feature_count
                feature_count += 1
    else:
        B, dim1, dim2 = x.shape
        if dim1 == 12:
            n_channels, n_time = dim1, dim2
            chunk_len = 50
            for i in range(n_time // chunk_len):
                t_start = i * chunk_len
                t_end = min((i + 1) * chunk_len, n_time)
                feature_mask[:, :, t_start:t_end] = feature_count
                feature_count += 1
        else:
            n_time, n_channels = dim1, dim2
            chunk_len = 50
            for i in range(n_time // chunk_len):
                t_start = i * chunk_len
                t_end = min((i + 1) * chunk_len, n_time)
                feature_mask[:, t_start:t_end, :] = feature_count
                feature_count += 1

    print(f"Total LIME features generated: {feature_count}")

    # Model wrapper
    def model_forward_probs(input_tensor):
        return torch.softmax(model(input_tensor), dim=1)

    with torch.no_grad():
        y_pred = torch.argmax(model_forward_probs(x), dim=1).item()

    # Baseline
    if baseline == 'zero':
        baselines = torch.zeros_like(x)
    elif baseline == 'noise':
        baselines = torch.randn_like(x) * 0.01
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    # Run LIME
    lime = Lime(model_forward_probs)
    print("Computing LIME attributions...")
    attributions = lime.attribute(
        inputs=x,
        target=y_pred,
        feature_mask=feature_mask,
        baselines=baselines,
        n_samples=5000,
        perturbations_per_eval=49,
        show_progress=True
    )

    # Plotting Data Prep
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

            beat_attr_interp = np.interp(np.arange(end - start),
                                        np.linspace(0, end - start, len(beat_attr)),
                                        beat_attr)
            attr_full[start:end] = beat_attr_interp

        attr_norm = attr_full / np.max(np.abs(attr_full)) if np.max(np.abs(attr_full)) > 0 else attr_full
        time_steps = np.arange(full_len)

    else:
        if x.shape[1] == 12:
            ecg_full = x[0, lead_idx, :].cpu().detach().numpy()
            attr_norm = attributions[0, lead_idx, :].cpu().detach().numpy()
        else:
            ecg_full = x[0, :, lead_idx].cpu().detach().numpy()
            attr_norm = attributions[0, :, lead_idx].cpu().detach().numpy()
        attr_norm = attr_norm / np.max(np.abs(attr_norm)) if np.max(np.abs(attr_norm)) > 0 else attr_norm
        time_steps = np.arange(len(ecg_full))

    # Plot
    fig, ax = plt.subplots(figsize=(20, 6))
    ax.plot(time_steps, ecg_full, 'k-', alpha=0.6, label='ECG Signal')
    
    extent = [time_steps[0], time_steps[-1], np.min(ecg_full), np.max(ecg_full)]
    im = ax.imshow(attr_norm[np.newaxis, :], aspect='auto', extent=extent,
                cmap='seismic', alpha=0.4, vmin=-1, vmax=1)
    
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
    print(f"Actual label {y_true} - {y_true_description}. Predicted {y_pred}")
    
    return attr_norm



LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

def run_lime_multilead(model, x, y_true_description, y_true, baseline='zero', full=None, r_peaks=None, pre_samples=99, post_samples=201):
    is_4d = len(x.shape) == 4

    # Feature mask
    feature_mask = torch.zeros_like(x, dtype=torch.long)
    feature_count = 0

    if is_4d:
        B, n_beats, n_time, n_channels = x.shape
        chunks_per_beat = 6
        chunk_len = n_time // chunks_per_beat
        for b in range(n_beats):
            for i in range(chunks_per_beat):
                t_start = i * chunk_len
                t_end = min((i + 1) * chunk_len, n_time)
                feature_mask[:, b, t_start:t_end, :] = feature_count
                feature_count += 1
    else:
        B, dim1, dim2 = x.shape
        if dim1 == 12:
            n_channels, n_time = dim1, dim2
            chunk_len = 50
            for i in range(n_time // chunk_len):
                t_start = i * chunk_len
                t_end = min((i + 1) * chunk_len, n_time)
                feature_mask[:, :, t_start:t_end] = feature_count
                feature_count += 1
        else:
            n_time, n_channels = dim1, dim2
            chunk_len = 50
            for i in range(n_time // chunk_len):
                t_start = i * chunk_len
                t_end = min((i + 1) * chunk_len, n_time)
                feature_mask[:, t_start:t_end, :] = feature_count
                feature_count += 1

    print(f"Total LIME features generated: {feature_count}")

    # Model wrapper
    def model_forward_probs(input_tensor):
        return torch.softmax(model(input_tensor), dim=1)

    with torch.no_grad():
        y_pred = torch.argmax(model_forward_probs(x), dim=1).item()

    # Baseline
    if baseline == 'zero':
        baselines = torch.zeros_like(x)
    elif baseline == 'noise':
        baselines = torch.randn_like(x) * 0.01
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    # Run LIME
    lime = Lime(model_forward_probs)
    print("Computing LIME attributions...")
    attributions = lime.attribute(
        inputs=x,
        target=y_pred,
        feature_mask=feature_mask,
        baselines=baselines,
        n_samples=5000,
        perturbations_per_eval=49,
        show_progress=True
    )

    n_leads = 12
    ecg_leads  = []   
    attr_leads = []  

    for lead_idx in range(n_leads):
        if is_4d and full is not None and r_peaks is not None:
            full_len = full.shape[2]
            attr_full = np.zeros(full_len)
            ecg_sig   = full[0, lead_idx, :].cpu().detach().numpy()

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

            attr_n = attr_full / np.max(np.abs(attr_full)) if np.max(np.abs(attr_full)) > 0 else attr_full

        else:
            if x.shape[1] == 12:          # (B, channels, time)
                ecg_sig = x[0, lead_idx, :].cpu().detach().numpy()
                attr_n  = attributions[0, lead_idx, :].cpu().detach().numpy()
            else:                          # (B, time, channels)
                ecg_sig = x[0, :, lead_idx].cpu().detach().numpy()
                attr_n  = attributions[0, :, lead_idx].cpu().detach().numpy()

            attr_n = attr_n / np.max(np.abs(attr_n)) if np.max(np.abs(attr_n)) > 0 else attr_n

        ecg_leads.append(ecg_sig)
        attr_leads.append(attr_n)

    # 12 subplots 
    fig, axes = plt.subplots(6, 2, figsize=(22, 20), sharex=False)
    axes = axes.flatten()   # iterate as a flat list

    for lead_idx in range(n_leads):
        ax       = axes[lead_idx]
        ecg_sig  = ecg_leads[lead_idx]
        attr_n   = attr_leads[lead_idx]
        time_steps = np.arange(len(ecg_sig))

        ax.plot(time_steps, ecg_sig, 'k-', alpha=0.7, linewidth=0.8)

        extent = [time_steps[0], time_steps[-1], ecg_sig.min(), ecg_sig.max()]
        im = ax.imshow(
            attr_n[np.newaxis, :],
            aspect='auto',
            extent=extent,
            cmap='seismic',
            alpha=0.45,
            vmin=-1, vmax=1
        )

        ax.set_title(f'Lead {LEAD_NAMES[lead_idx]}', fontsize=13, fontweight='bold')
        ax.set_ylabel('Amplitude', fontsize=10)
        ax.tick_params(axis='both', which='major', labelsize=10)
        ax.set_ylim(ecg_sig.min() - 0.05 * abs(ecg_sig.min()),
                    ecg_sig.max() + 0.05 * abs(ecg_sig.max()))

    # Shared x-label
    for ax in axes[-2:]:
        ax.set_xlabel('Time Step', fontsize=11)

    # Single shared colorbar on the right
    fig.subplots_adjust(right=0.88, hspace=0.45, wspace=0.3)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Importance (Normalised)', fontsize=13)
    cbar.ax.tick_params(labelsize=11)

    fig.suptitle(
        f'LIME Attributions — All 12 Leads\n'
        f'True: {y_true} ({y_true_description})  |  Predicted: {y_pred}',
        fontsize=14, fontweight='bold', y=0.995
    )

    plt.show()

    for lead_idx, attr_n in enumerate(attr_leads):
        print(f"Lead {LEAD_NAMES[lead_idx]:>3s} | "
              f"Range [{attr_n.min():.3f}, {attr_n.max():.3f}] | "
              f"Mean |attr|: {np.mean(np.abs(attr_n)):.4f}")

    print(f"\nActual label {y_true} - {y_true_description}. Predicted {y_pred}")

    return attr_leads   

def run_lime_multilead_independently(model, x, y_true_description, y_true, baseline='zero', full=None, r_peaks=None, pre_samples=99, post_samples=201, leads=None):
    is_4d = len(x.shape) == 4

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

    # Feature mask
    feature_mask = torch.zeros_like(x, dtype=torch.long)
    feature_count = 0

    if is_4d:
        B, n_beats, n_time, n_channels = x.shape
        chunks_per_beat = 3
        chunk_len = n_time // chunks_per_beat
        for b in range(n_beats):
            for ch in range(n_channels):
                for i in range(chunks_per_beat):
                    t_start = i * chunk_len
                    t_end = min((i + 1) * chunk_len, n_time)
                    feature_mask[:, b, t_start:t_end, ch] = feature_count
                    feature_count += 1
    else:
        B, dim1, dim2 = x.shape
        if dim1 == 12:
            n_channels, n_time = dim1, dim2
            chunk_len = 100
            for ch in range(n_channels):
                for i in range(n_time // chunk_len):
                    t_start = i * chunk_len
                    t_end = min((i + 1) * chunk_len, n_time)
                    feature_mask[:, ch, t_start:t_end] = feature_count
                    feature_count += 1
        else:
            n_time, n_channels = dim1, dim2
            chunk_len = 100
            for ch in range(n_channels):
                for i in range(n_time // chunk_len):
                    t_start = i * chunk_len
                    t_end = min((i + 1) * chunk_len, n_time)
                    feature_mask[:, t_start:t_end, ch] = feature_count
                    feature_count += 1

    print(f"Total LIME features generated: {feature_count}")

    # Model wrapper
    def model_forward_probs(input_tensor):
        return model(input_tensor)

    with torch.no_grad():
        y_pred = torch.argmax(model_forward_probs(x), dim=1).item()

    # Baseline
    if baseline == 'zero':
        baselines = torch.zeros_like(x)
    elif baseline == 'noise':
        baselines = torch.randn_like(x) * 0.01
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    # Run LIME
    lime = Lime(model_forward_probs)
    print("Computing LIME attributions...")
    attributions = lime.attribute(
        inputs=x,
        target=y_pred,
        feature_mask=feature_mask,
        baselines=baselines,
        n_samples=50000,
        perturbations_per_eval=500,
        show_progress=True
    )

    # --- Build per-lead arrays (all 12, for return value) ---
    ecg_leads  = []
    attr_leads = []

    for lead_idx in range(n_leads):
        if is_4d and full is not None and r_peaks is not None:
            full_len = full.shape[2]
            attr_full = np.zeros(full_len)
            ecg_sig   = full[0, lead_idx, :].cpu().detach().numpy()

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

            attr_n = attr_full / np.max(np.abs(attr_full)) if np.max(np.abs(attr_full)) > 0 else attr_full

        else:
            if x.shape[1] == 12:          # (B, channels, time)
                ecg_sig = x[0, lead_idx, :].cpu().detach().numpy()
                attr_n  = attributions[0, lead_idx, :].cpu().detach().numpy()
            else:                          # (B, time, channels)
                ecg_sig = x[0, :, lead_idx].cpu().detach().numpy()
                attr_n  = attributions[0, :, lead_idx].cpu().detach().numpy()

            attr_n = attr_n / np.max(np.abs(attr_n)) if np.max(np.abs(attr_n)) > 0 else attr_n

        ecg_leads.append(ecg_sig)
        attr_leads.append(attr_n)

    # --- Plot selected leads, stacked with minimal whitespace ---
    n_plot = len(leads_to_plot)
    fig, axes = plt.subplots(
        n_plot, 1,
        figsize=(22, 1.6 * n_plot),
        sharex=True,
        gridspec_kw={'hspace': 0.08}
    )
    if n_plot == 1:
        axes = [axes]

    for plot_idx, lead_idx in enumerate(leads_to_plot):
        ax       = axes[plot_idx]
        ecg_sig  = ecg_leads[lead_idx]
        attr_n   = attr_leads[lead_idx]
        time_steps = np.arange(len(ecg_sig))

        ecg_min, ecg_max = np.min(ecg_sig), np.max(ecg_sig)
        if ecg_min == ecg_max:
            ecg_min -= 0.1
            ecg_max += 0.1

        margin = (ecg_max - ecg_min) * 0.05
        ax.set_ylim(ecg_min - margin, ecg_max + margin)

        ax.plot(time_steps, ecg_sig, 'k-', alpha=0.6, linewidth=0.8)

        extent = [time_steps[0], time_steps[-1], ecg_min - margin, ecg_max + margin]
        im = ax.imshow(
            attr_n[np.newaxis, :],
            aspect='auto',
            extent=extent,
            cmap='seismic',
            alpha=0.45,
            vmin=-1, vmax=1
        )

        # Lead label inside the plot
        ax.text(
            0.002, 0.5, lead_names[lead_idx],
            transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='center',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.6, ec='none')
        )

        ax.set_yticks([])
        ax.tick_params(axis='x', labelsize=13)

        # Colorbar only on the last subplot
        if plot_idx == n_plot - 1:
            cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
            cbar.set_label('Importance (Normalised)', fontsize=14)
            cbar.ax.tick_params(labelsize=13)

    axes[-1].set_xlabel('Time Step', fontsize=14)

    plt.show()

    # Print stats for plotted leads
    for lead_idx in leads_to_plot:
        attr_n = attr_leads[lead_idx]
        print(f"Lead {lead_names[lead_idx]:>3s} | "
              f"Range [{attr_n.min():.3f}, {attr_n.max():.3f}] | "
              f"Mean |attr|: {np.mean(np.abs(attr_n)):.4f}")

    print(f"\nActual label {y_true} - {y_true_description}. Predicted {y_pred}")

    return attr_leads