import matplotlib.pyplot as plt

def plot_ecg_leads(x):
    lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    
    fig, axes = plt.subplots(12, 1, figsize=(20, 18), sharex=True, gridspec_kw={'hspace': 0.1})
    
    for i, ax in enumerate(axes):
        if x.shape[1] == 12:  # channels-first
            signal = x[0, i, :].cpu().detach().numpy()
        else:                  # channels-last
            signal = x[0, :, i].cpu().detach().numpy()
        
        ax.plot(signal, 'k-', linewidth=0.8)
        ax.text(0.002, 0.5, lead_names[i], transform=ax.transAxes,
                fontsize=11, fontweight='bold', va='center')
        ax.set_yticks([])
    
    axes[-1].set_xlabel('Time Step')
    plt.suptitle('ECG - All 12 Leads', fontsize=13)
    plt.show()
