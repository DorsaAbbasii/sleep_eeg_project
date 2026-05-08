import mne
import numpy as np
from collections import Counter

psg_path = "data/raw/SC4001E0-PSG.edf"
hyp_path = "data/raw/SC4001EC-Hypnogram.edf"

raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)

annotations = mne.read_annotations(hyp_path)
raw.set_annotations(annotations)

print("===================================")
print("BASIC FILE INFORMATION")
print("===================================")

print("Channels:")
for ch in raw.ch_names:
    print("-", ch)

duration_hours = raw.n_times / raw.info["sfreq"] / 3600
print("\nSampling frequency:", raw.info["sfreq"], "Hz")
print("Recording duration:", round(duration_hours, 2), "hours")

print("\nAnnotation labels:")
print(Counter(raw.annotations.description))

print("\nFirst 10 annotations:")
for onset, duration, desc in zip(
    raw.annotations.onset[:10],
    raw.annotations.duration[:10],
    raw.annotations.description[:10],
):
    print(f"{onset:.1f}s | {duration:.1f}s | {desc}")

raw_eeg = raw.copy().pick_channels(["EEG Fpz-Cz", "EEG Pz-Oz"])

data = raw_eeg.get_data()

print("\n===================================")
print("EEG SIGNAL QUALITY CHECK")
print("===================================")

print("NaN values:", np.isnan(data).sum())
print("Infinite values:", np.isinf(data).sum())

for ch_name, ch_data in zip(raw_eeg.ch_names, data):
    print(
        ch_name,
        "| min µV:", round(ch_data.min() * 1e6, 2),
        "| max µV:", round(ch_data.max() * 1e6, 2),
        "| std µV:", round(ch_data.std() * 1e6, 2),
    )

raw_eeg.plot(duration=30, n_channels=2)
raw_eeg.compute_psd(fmax=45).plot()