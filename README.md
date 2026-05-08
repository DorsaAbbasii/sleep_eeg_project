\# Sleep-EDF EEG Sleep Stage Classification



This project implements a machine-learning pipeline for automatic sleep-stage classification using EEG channels from the Sleep-EDF Expanded dataset.



\## Dataset



This project uses EEG channels `Fpz-Cz` and `Pz-Oz` from the Sleep-EDF Expanded dataset available through PhysioNet. The original recordings are polysomnographic recordings, but this project uses only EEG channels for classification.



Raw EDF files are not included in this repository. Users should download the dataset directly from PhysioNet.



\## Pipeline



The pipeline includes:



1\. EDF loading

2\. Hypnogram parsing

3\. 30-second epoch creation

4\. Spectral EEG feature extraction

5\. Subject-independent model evaluation

6\. Random Forest feature-importance analysis



\## Current Results



Using 10 Sleep-EDF recordings:



\- Total EEG epochs: 10,018

\- Classes: Wake, N1, N2, N3, REM

\- Best model: Random Forest

\- Subject-independent accuracy: 0.80

\- Macro-F1: 0.74

\- Weighted-F1: 0.80



\## Notes



This is a preliminary research prototype. Future work includes more subjects, artifact-aware preprocessing, gamma-band ablation, and comparison with EEG-only datasets.



\## References



\[1] B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, and J. J. L. Oberyé, “Analysis of a sleep-dependent neuronal feedback loop: The slow-wave microcontinuity of the EEG,” IEEE Transactions on Biomedical Engineering, vol. 47, no. 9, pp. 1185–1194, 2000.



\[2] A. L. Goldberger et al., “PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals,” Circulation, vol. 101, no. 23, pp. e215–e220, 2000.

