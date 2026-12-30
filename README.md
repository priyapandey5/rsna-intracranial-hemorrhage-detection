

# Intracranial Hemorrhage Detection on Head CT Scans (RSNA)

A multi-label deep learning pipeline built with **PyTorch** and **pydicom** to detect and classify acute intracranial hemorrhage subtypes from raw head CT DICOM scans. It features 3-channel Hounsfield Unit (HU) windowing, leakage-free patient-level splitting, class-imbalance weighting, precision-recall threshold calibration, mixed precision (`torch.amp`) training, and **Grad-CAM** visual explainability.

![Grad-CAM Brain Bleed Localization](gradcam_brain_bleed_v2.png) 

---

## Project Overview

Intracranial hemorrhage (ICH) is a life-threatening medical emergency requiring rapid localization and subtype identification on non-contrast head CT scans. Using the **RSNA Intracranial Hemorrhage Detection** dataset, this model predicts probabilities across **6 target classes**:
1. **`any`** — Presence of any intracranial hemorrhage
2. **`epidural`** — Bleeding between the skull and dura mater
3. **`intraparenchymal`** — Bleeding within the brain tissue
4. **`intraventricular`** — Bleeding inside the brain's ventricular system
5. **`subarachnoid`** — Bleeding in the subarachnoid space
6. **`subdural`** — Bleeding beneath the dura mater

---

## Key Technical Highlights

* **Multi-Window Hounsfield Unit (HU) Stacking:** Converts raw DICOM pixels into calibrated Hounsfield Units (`RescaleSlope` and `RescaleIntercept`) and stacks three clinical CT windows into a 3-channel `256x256` input tensor:
  * **Channel 0 — Brain Window (`WL: 40, WW: 80`):** Soft brain tissue and acute parenchymal blood.
  * **Channel 1 — Subdural Window (`WL: 80, WW: 200`):** Blood along the inner skull boundary.
  * **Channel 2 — Bone Window (`WL: 600, WW: 2800`):** Skull fractures and high-density calcifications.
* **Leakage-Free Patient Split:** Uses `GroupShuffleSplit` grouped by `PatientID` (80/20 split across 1,500 patients scanned via parallel streaming) so slices from the same patient never overlap between training and validation.
* **Class-Imbalance & Training Optimization:** Combines inverse-frequency `pos_weight` scaling (capped at `5.0`) with competition class weighting (`2.0` for `any`, `1.0` for subtypes) inside `BCEWithLogitsLoss`, `Dropout(0.3)`, safe CT augmentations (horizontal flip, `±15°` rotation), `AdamW`, cosine annealing, and mixed precision (`torch.amp`) over 8 epochs.
* **Threshold Calibration & Explainability:** Optimizes per-subtype operating thresholds via Precision-Recall curves and generates **Grad-CAM** overlays from ResNet50's final convolutional block (`layer4`) to highlight suspected bleeding regions.

---

## Validation Results (v2 — 1,500 Patients, 256×256, 8 Epochs)

Evaluated on held-out patient CT slices using the best validation checkpoint (`best_brain_bleed_resnet50.pth`):

| Target Class | Validation Positives | ROC-AUC | Optimal Threshold | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **`any` (Overall Bleed)** | 104 | **0.9283** | 0.7105 | **0.7380** |
| **`intraventricular`** | 25 | **0.9336** | 0.5704 | **0.6071** |
| **`intraparenchymal`** | 31 | **0.9232** | 0.7484 | **0.7097** |
| **`subdural`** | 39 | **0.8905** | 0.6047 | **0.5067** |
| **`subarachnoid`** | 38 | **0.8803** | 0.3405 | 0.4630 |
| **`epidural`** | 2 | **0.8081** | 0.0516 | 0.1333 |

### Baseline vs. Upgraded (v1 → v2)
| Metric | v1 (600 patients, 224×224) | **v2 (1,500 patients, 256×256 + Augmentations)** | Improvement |
| :--- | :---: | :---: | :---: |
| **`any` ROC-AUC** | 0.8333 | **0.9283** | **+0.0950** |
| **`any` F1-Score** | 0.5484 | **0.7380** | **+0.1896** |
| **`intraparenchymal` ROC-AUC** | 0.7606 | **0.9232** | **+0.1626** |
| **`intraventricular` ROC-AUC** | 0.7893 | **0.9336** | **+0.1443** |

---

## Sample Inference (Unseen Patient Slice: `ID_0004a5701`)

Applying the calibrated thresholds achieved **5/6 exact subtype predictions**:

| Class | Predicted Prob | Threshold | Prediction | Actual |
| :--- | :---: | :---: | :---: | :---: |
| **`any`** | 0.9943 | 0.71 | **1** | 1 |
| **`epidural`** | 0.0150 | 0.05 | **0** | 0 |
| **`intraparenchymal`** | 0.3433 | 0.75 | **0** | 0 |
| **`intraventricular`** | 0.0658 | 0.57 | **0** | 0 |
| **`subarachnoid`** | 0.6891 | 0.34 | 1 | 0 |
| **`subdural`** | 0.9629 | 0.60 | **1** | 1 |

---

## Repository Structure

```text
brain-bleed-ct-detection/
├── brain_bleed_detection.ipynb   # End-to-end DICOM preprocessing, training, Grad-CAM & threshold calibration
├── gradcam_brain_bleed_v2.png    # Brain Window CT vs. Grad-CAM activation overlay
└── README.md                     # Project documentation and benchmark metrics
Author
Priya Pandey — MCA Student & AI/ML Developer

GitHub: @priyapandey5
