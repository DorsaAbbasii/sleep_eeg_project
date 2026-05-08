from pathlib import Path
from collections import Counter

import mne
import numpy as np
import pandas as pd


PSG_PATH = "data/raw/SC4001E0-PSG.edf"
HYPNOGRAM_PATH = "data/raw/SC4001EC-Hypnogram.edf"

EPOCH_SECONDS = 30
SUBJECT_ID = "SC4001"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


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


def get_label_at_time(time_sec, annotation_intervals):
    for start, end, desc in annotation_intervals:
        if start <= time_sec < end:
            return LABEL_MAPPING.get(str(desc))
    return None


def main():
    print("Loading PSG file...")
    raw = mne.io.read_raw_edf(PSG_PATH, preload=True, verbose=False)

    print("Loading hypnogram annotations...")
    annotations = mne.read_annotations(HYPNOGRAM_PATH)
    raw.set_annotations(annotations)

    print("Keeping only EEG channels...")
    raw.pick(["EEG Fpz-Cz", "EEG Pz-Oz"])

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

    first_sleep = min(start for start, end in sleep_intervals)
    last_sleep = max(end for start, end in sleep_intervals)

    crop_start = max(0, first_sleep - 30 * 60)
    crop_end = min(raw.times[-1], last_sleep + 30 * 60)

    print("\nSleep window:")
    print("First sleep starts at hour:", round(first_sleep / 3600, 2))
    print("Last sleep ends at hour:", round(last_sleep / 3600, 2))
    print("Crop start hour:", round(crop_start / 3600, 2))
    print("Crop end hour:", round(crop_end / 3600, 2))

    print("\nCropping signal...")
    raw.crop(tmin=crop_start, tmax=crop_end)

    print("Filtering EEG: 0.5–40 Hz...")
    raw.filter(l_freq=0.5, h_freq=40.0, verbose=False)

    data = raw.get_data()
    sfreq = raw.info["sfreq"]

    samples_per_epoch = int(EPOCH_SECONDS * sfreq)
    n_epochs = data.shape[1] // samples_per_epoch

    rows = []

    print("\nCreating 30-second epochs...")

    for epoch_idx in range(n_epochs):
        start_sample = epoch_idx * samples_per_epoch
        end_sample = start_sample + samples_per_epoch

        epoch_start_time = crop_start + epoch_idx * EPOCH_SECONDS
        epoch_center_time = epoch_start_time + EPOCH_SECONDS / 2

        label = get_label_at_time(epoch_center_time, annotation_intervals)

        if label is None:
            continue

        epoch_data = data[:, start_sample:end_sample]

        max_abs_uv = np.max(np.abs(epoch_data)) * 1e6

        if max_abs_uv > 500:
            continue

        rows.append(
            {
                "subject": SUBJECT_ID,
                "epoch": epoch_idx,
                "start_time_sec": epoch_start_time,
                "label": label,
                "max_abs_uv": round(max_abs_uv, 2),
            }
        )

    df = pd.DataFrame(rows)

    print("\n===================================")
    print("EPOCH CREATION RESULT")
    print("===================================")
    print("Number of usable epochs:", len(df))

    print("\nLabel distribution:")
    print(Counter(df["label"]))

    output_path = RESULTS_DIR / "sc4001_epochs_labels.csv"
    df.to_csv(output_path, index=False)

    print("\nSaved file:")
    print(output_path)


if __name__ == "__main__":
    main()
    