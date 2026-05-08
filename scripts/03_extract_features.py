from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch


PSG_PATH = "data/raw/SC4001E0-PSG.edf"
LABELS_PATH = "results/sc4001_epochs_labels.csv"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

EPOCH_SECONDS = 30
CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]

FREQ_BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40),
}


def bandpower(signal_uv, sfreq, band):
    """
    Calculate absolute band power using Welch PSD.
    signal_uv is in microvolts.
    """
    low, high = band

    freqs, psd = welch(
        signal_uv,
        fs=sfreq,
        nperseg=min(1024, len(signal_uv)),
    )

    band_mask = (freqs >= low) & (freqs <= high)

    if not np.any(band_mask):
        return 0.0

    return np.trapezoid(psd[band_mask], freqs[band_mask])


def main():
    print("Loading epoch labels...")
    labels_df = pd.read_csv(LABELS_PATH)

    print("Loading PSG file...")
    raw = mne.io.read_raw_edf(PSG_PATH, preload=True, verbose=False)

    print("Keeping only EEG channels...")
    raw.pick(CHANNELS)

    print("Filtering EEG: 0.5–40 Hz...")
    raw.filter(l_freq=0.5, h_freq=40.0, verbose=False)

    # Use the same crop window from Step 2
    crop_start = labels_df["start_time_sec"].min()
    crop_end = labels_df["start_time_sec"].max() + EPOCH_SECONDS

    print("Cropping from hour:", round(crop_start / 3600, 2))
    print("Cropping to hour:", round(crop_end / 3600, 2))

    raw.crop(tmin=crop_start, tmax=crop_end)

    data = raw.get_data()  # volts
    sfreq = raw.info["sfreq"]

    samples_per_epoch = int(EPOCH_SECONDS * sfreq)

    feature_rows = []

    print("Extracting features...")

    for _, row in labels_df.iterrows():
        epoch_idx = int(row["epoch"])
        label = row["label"]

        start_sample = epoch_idx * samples_per_epoch
        end_sample = start_sample + samples_per_epoch

        # Because we cropped starting from crop_start, shift epoch index
        shifted_epoch_idx = int((row["start_time_sec"] - crop_start) / EPOCH_SECONDS)
        start_sample = shifted_epoch_idx * samples_per_epoch
        end_sample = start_sample + samples_per_epoch

        epoch_data = data[:, start_sample:end_sample]

        if epoch_data.shape[1] != samples_per_epoch:
            continue

        features = {
            "subject": row["subject"],
            "epoch": epoch_idx,
            "start_time_sec": row["start_time_sec"],
            "label": label,
        }

        for ch_idx, ch_name in enumerate(CHANNELS):
            signal_uv = epoch_data[ch_idx] * 1e6

            prefix = ch_name.replace("EEG ", "").replace("-", "_")

            features[f"{prefix}_mean"] = np.mean(signal_uv)
            features[f"{prefix}_std"] = np.std(signal_uv)
            features[f"{prefix}_min"] = np.min(signal_uv)
            features[f"{prefix}_max"] = np.max(signal_uv)

            total_power = bandpower(signal_uv, sfreq, (0.5, 40))
            features[f"{prefix}_total_power"] = total_power

            for band_name, band_range in FREQ_BANDS.items():
                power = bandpower(signal_uv, sfreq, band_range)
                features[f"{prefix}_{band_name}_power"] = power

                if total_power > 0:
                    features[f"{prefix}_{band_name}_relative_power"] = power / total_power
                else:
                    features[f"{prefix}_{band_name}_relative_power"] = 0.0

        feature_rows.append(features)

    features_df = pd.DataFrame(feature_rows)

    output_path = RESULTS_DIR / "sc4001_features.csv"
    features_df.to_csv(output_path, index=False)

    print("\n===================================")
    print("FEATURE EXTRACTION RESULT")
    print("===================================")
    print("Number of feature rows:", len(features_df))
    print("Number of columns:", len(features_df.columns))

    print("\nFirst 5 rows:")
    print(features_df.head())

    print("\nSaved file:")
    print(output_path)


if __name__ == "__main__":
    main()
