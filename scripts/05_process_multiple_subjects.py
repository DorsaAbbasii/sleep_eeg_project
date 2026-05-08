from pathlib import Path
from collections import Counter

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import trapezoid


RAW_DIR = Path("data/raw")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

EPOCH_SECONDS = 30
EEG_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]

LABEL_MAPPING = {
    "Sleep stage W": "Wake",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}

SLEEP_LABELS = {
    "Sleep stage 1",
    "Sleep stage 2",
    "Sleep stage 3",
    "Sleep stage 4",
    "Sleep stage R",
}

FREQ_BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40),
}


def get_subject_key(file_path: Path) -> str:
    """
    Sleep-EDF PSG and Hypnogram files do not always have exactly the same full name.
    Example:
        SC4001E0-PSG.edf
        SC4001EC-Hypnogram.edf

    The first 6 characters usually identify the subject/night pair:
        SC4001
    """
    return file_path.name[:6]


def find_file_pairs():
    psg_files = sorted(RAW_DIR.glob("*-PSG.edf"))
    hypnogram_files = sorted(RAW_DIR.glob("*-Hypnogram.edf"))

    hypnogram_by_key = {
        get_subject_key(file): file
        for file in hypnogram_files
    }

    pairs = []

    for psg_file in psg_files:
        key = get_subject_key(psg_file)
        hypnogram_file = hypnogram_by_key.get(key)

        if hypnogram_file is None:
            print(f"WARNING: No hypnogram found for {psg_file.name}")
            continue

        pairs.append((key, psg_file, hypnogram_file))

    return pairs


def bandpower(signal_uv, sfreq, band):
    low, high = band

    freqs, psd = welch(
        signal_uv,
        fs=sfreq,
        nperseg=min(1024, len(signal_uv)),
    )

    band_mask = (freqs >= low) & (freqs <= high)

    if not np.any(band_mask):
        return 0.0

    return trapezoid(psd[band_mask], freqs[band_mask])


def get_label_at_time(time_sec, annotation_intervals):
    for start, end, desc in annotation_intervals:
        if start <= time_sec < end:
            return LABEL_MAPPING.get(str(desc))
    return None


def process_one_subject(subject_id, psg_path, hypnogram_path):
    print("\n===================================")
    print(f"Processing subject: {subject_id}")
    print("===================================")
    print("PSG:", psg_path.name)
    print("Hypnogram:", hypnogram_path.name)

    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)
    annotations = mne.read_annotations(hypnogram_path)
    raw.set_annotations(annotations)

    missing_channels = [ch for ch in EEG_CHANNELS if ch not in raw.ch_names]
    if missing_channels:
        print(f"Skipping {subject_id}: missing channels {missing_channels}")
        return []

    raw.pick(EEG_CHANNELS)

    annotation_intervals = []
    for onset, duration, desc in zip(
        raw.annotations.onset,
        raw.annotations.duration,
        raw.annotations.description,
    ):
        annotation_intervals.append((onset, onset + duration, desc))

    sleep_intervals = [
        (start, end)
        for start, end, desc in annotation_intervals
        if str(desc) in SLEEP_LABELS
    ]

    if not sleep_intervals:
        print(f"Skipping {subject_id}: no sleep intervals found")
        return []

    first_sleep = min(start for start, end in sleep_intervals)
    last_sleep = max(end for start, end in sleep_intervals)

    crop_start = max(0, first_sleep - 30 * 60)
    crop_end = min(raw.times[-1], last_sleep + 30 * 60)

    print("First sleep hour:", round(first_sleep / 3600, 2))
    print("Last sleep hour:", round(last_sleep / 3600, 2))
    print("Crop start hour:", round(crop_start / 3600, 2))
    print("Crop end hour:", round(crop_end / 3600, 2))

    raw.crop(tmin=crop_start, tmax=crop_end)
    raw.filter(l_freq=0.5, h_freq=40.0, verbose=False)

    data = raw.get_data()
    sfreq = raw.info["sfreq"]

    samples_per_epoch = int(EPOCH_SECONDS * sfreq)
    n_epochs = data.shape[1] // samples_per_epoch

    rows = []

    for epoch_idx in range(n_epochs):
        start_sample = epoch_idx * samples_per_epoch
        end_sample = start_sample + samples_per_epoch

        epoch_start_time = crop_start + epoch_idx * EPOCH_SECONDS
        epoch_center_time = epoch_start_time + EPOCH_SECONDS / 2

        label = get_label_at_time(epoch_center_time, annotation_intervals)

        if label is None:
            continue

        epoch_data = data[:, start_sample:end_sample]

        if epoch_data.shape[1] != samples_per_epoch:
            continue

        max_abs_uv = np.max(np.abs(epoch_data)) * 1e6

        # Remove very large artifact epochs
        if max_abs_uv > 500:
            continue

        features = {
            "subject": subject_id,
            "epoch": epoch_idx,
            "start_time_sec": epoch_start_time,
            "label": label,
            "max_abs_uv": round(max_abs_uv, 2),
        }

        for ch_idx, ch_name in enumerate(EEG_CHANNELS):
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

        rows.append(features)

    print("Usable epochs:", len(rows))

    if rows:
        labels = [row["label"] for row in rows]
        print("Label distribution:", Counter(labels))

    return rows


def main():
    print("Searching for PSG/Hypnogram pairs...")

    pairs = find_file_pairs()

    print("Found pairs:", len(pairs))

    if not pairs:
        print("No valid PSG/Hypnogram pairs found.")
        return

    all_rows = []

    for subject_id, psg_path, hypnogram_path in pairs:
        try:
            subject_rows = process_one_subject(subject_id, psg_path, hypnogram_path)
            all_rows.extend(subject_rows)
        except Exception as error:
            print(f"ERROR while processing {subject_id}: {error}")

    if not all_rows:
        print("No features were created.")
        return

    features_df = pd.DataFrame(all_rows)

    output_path = RESULTS_DIR / "all_subjects_features.csv"
    features_df.to_csv(output_path, index=False)

    print("\n===================================")
    print("MULTI-SUBJECT FEATURE EXTRACTION RESULT")
    print("===================================")
    print("Number of subjects:", features_df["subject"].nunique())
    print("Number of rows/epochs:", len(features_df))
    print("Number of columns:", len(features_df.columns))

    print("\nLabel distribution:")
    print(features_df["label"].value_counts())

    print("\nSubjects:")
    print(features_df["subject"].value_counts())

    print("\nSaved file:")
    print(output_path)


if __name__ == "__main__":
    main()