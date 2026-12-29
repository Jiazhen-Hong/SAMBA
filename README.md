# SAMBA: Toward an EEG Foundation Model via Differential Mamba and Coordinate-Driven Spatial Embedding

![SAMBA Total Downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FJiazhen-Hong%2FSAMBA%2Fmain%2Fbadges%2Fdownloads-all.json)

**Accepted to the NeurReps 2026 Proceedings Track at NeurIPS 2026.**

**Last updated: November 2026**

> **Update:** [SAMBA-2s](https://huggingface.co/Dcode-AI/SAMBA-2s) and [SAMBA-100s](https://huggingface.co/Dcode-AI/SAMBA-100s) checkpoints are now available on Hugging Face.

**SAMBA** is a scalable self-supervised framework for long-sequence EEG foundation modeling. It integrates 3D coordinate-driven spatial embedding and differential Mamba modules to enable robust, efficient, and generalizable EEG representation learning across diverse recording configurations and cognitive tasks.

<p align="center">
  <img src="./Figures/SAMBA.png" alt="SAMBA Overview" width="900"/>
</p>

---

## Abstract

Modeling long EEG sequences is critical for developing generalizable neural representations, particularly due to the high temporal resolution and extended durations often required to capture brain dynamics. While transformer-based models have shown success on short EEG segments, their quadratic complexity prevents effective scaling to long contexts. Additionally, the diversity in EEG montages and subject variability presents significant generalization challenges.

We introduce **SAMBA**, a self-supervised learning framework featuring a U-shaped encoder-decoder architecture built on the linear-time **Mamba** module. SAMBA incorporates:

1. **Temporal Semantic Random Masking** — to reconstruct semantically masked segments in long sequences;
2. **Multi-Head Differential Mamba** — to reduce redundancy and enhance salient temporal features;
3. **Coordinate-Driven Spatial Embedding (CDSE)** — to learn robust 3D spatial representations across heterogeneous EEG devices.

Evaluations across **13 EEG datasets** covering a range of tasks, montages, and sequence lengths demonstrate competitive or improved performance compared with recent state-of-the-art methods, while maintaining low memory usage and efficient inference. In addition, the learned spatial weights exhibit strong alignment with task-relevant neurophysiological regions, highlighting the interpretability of SAMBA.

<!-- > 📌 The code is available at: https://github.com/anon1280/SAMBA -->

---

## Learnable Spatial Embedding Visualization

The figure below illustrates the **Coordinate-Driven Spatial Embedding (CDSE)** module and its alignment with neurophysiological topology:

<p align="center">
  <img src="./Figures/CDSE.png" alt="CDSE Overview" width="800"/>
</p>


<table align="center">
  <tr>
    <td align="center">
        <img src="./Figures/Topo_gif/EyesState_GIF.gif" alt="Eyes State" width="250"/><br/>
      <b>Eyes Close/Open</b><br/>
      Emphasizes the <u>frontal lobe</u>, consistent with alpha modulation during eye closure[1].
    </td>
    <td align="center">
      <img src="./Figures/Topo_gif/DriverDistraction_GIF.gif" alt="Driver Distraction" width="250"/><br/>
      <b>Driver Distraction</b><br/>
      Highlights the <u>left temporal lobe</u>, associated with auditory processing (conversation during driving) and cognitive control under distraction[2].
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="./Figures/Topo_gif/STEW_GIF.gif" alt="Workload Estimation" width="250"/><br/>
      <b>Workload Estimation</b><br/>
      Focuses on the <u>left frontal region</u>, linked to stress-induced workload processing[3].
    </td>
    <td align="center">
      <img src="./Figures/Topo_gif/TUAB_GIF.gif" alt="Seizure" width="250"/><br/>
      <b>Abnormal Detection (Seizure)</b><br/>
      Shows <u>occipital dominance</u>, consistent with findings that occipital electrodes yield better performance for distinguishing abnormal EEG[4].
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="./Figures/Topo_gif/MI_GIF.gif" alt="Motor Imagery" width="250"/><br/>
      <b>Motor Imagery</b><br/>
      Localizes around the <u>motor cortex</u>, reflecting sensorimotor activity during imagery tasks[5].
    </td>
  </tr>
</table>

#### References
<!-- <div style="font-size: smaller"> -->
<sub>
[1] S. Hoffmann et al. The correction of eye blink artefacts in the EEG: a comparison of two prominent methods. PLOS ONE, 3(8):e3004, 2008.  <br/>
[2] G. Li et al. Drivers’ EEG responses to different distraction tasks. Auto. Innov., 6(1):20–31, 2023.  <br/>
[3] G. Berretz et al. Acute stress increases left hemispheric activity measured via changes in frontal alpha asymmetries. iScience, 25(2), 2022.  <br/>
[4] S. Lopez et al. Automated identification of abnormal adult EEGs. In Proc. IEEE SPMB, pp. 1–5, 2015.  <br/>
[5] J. Hong et al. A deep learning framework based on dynamic channel selection for early classification of left and right hand motor imagery tasks. In Proc. IEEE EMBC, pp. 3550–3553, 2022.  <br/>
</sub>
<!-- </div> -->

## Pretrained models

Two retrained checkpoints are available on Hugging Face:

| Checkpoint | Pretraining data | Window |
|---|---|---|
| [SAMBA-2s](https://huggingface.co/Dcode-AI/SAMBA-2s) | Emotiv, HBN, Muse, DICE | 2 s at 128 Hz |
| [SAMBA-100s](https://huggingface.co/Dcode-AI/SAMBA-100s) | TUAB | 100 s at 128 Hz |

This work was developed during my 2025 internship at Emotiv. The original
checkpoints are no longer available, so we retrained both models.
SAMBA-100s reproduces the original training method. SAMBA-2s adds HBN, Muse,
and DICE to the Emotiv data to increase spatial diversity across electrode
layouts. The suffix indicates the pretraining window; both encoders accept
other input lengths and channel layouts. See
[checkpoint details](checkpoints/README.md) for preprocessing and evaluation.

Install in a CUDA environment with PyTorch and Mamba-2:

```bash
pip install -e '.[mamba,hub]'
```

Download either checkpoint:

```python
from huggingface_hub import snapshot_download

variant = "SAMBA-100s"  # or "SAMBA-2s"
snapshot_download(
    repo_id=f"Dcode-AI/{variant}",
    local_dir=f"checkpoints/{variant}",
)
```

Load the downloaded checkpoint:

```python
import torch
from samba_eeg import SambaModel

model = SambaModel.from_pretrained("checkpoints/SAMBA-100s").cuda().eval()
# signals: [B, C, T]; positions: [C, 3], in input-channel order.
# Use real electrode coordinates in the same coordinate system as the montage.
with torch.inference_mode():
    features = model.encode(signals.cuda(), positions.cuda())  # [B, T//8, 128]
```

With NeuralBench installed, evaluate the frozen encoder with a mean-pooled
linear probe:

```bash
python scripts/evaluate_neuralbench.py checkpoints/SAMBA-100s \
  --task pathology --name samba-100s --no-download --no-prepare
```

The last two flags reuse existing data and prepared caches. Omit them when
NeuralBench needs to download or prepare a supported dataset.

## Repository Structure
```plaintext
SAMBA/
├── src/samba_eeg/        # Loader and model for the retrained checkpoints
├── scripts/             # NeuralBench evaluation
├── checkpoints/         # Checkpoint notes; weights stored separately
├── Env-requirement/     # Environment configs with dated backups
├── Models/              # Model architecture implementations
├── utility/             # Supporting functions: data loading, masking, loss, evaluation
├── Figures/             # Diagrams and visualizations
├── Montage/             # EEG montage metadata for multiple devices
├── Main(SAMBA).py       # Main experiment entry point
└── README.md            # Project overview
```

## Citation

If you find this work useful, please cite the NeurReps 2026 proceedings paper:

```bibtex
@inproceedings{hong2026samba,
  title     = {{SAMBA}: Toward an {EEG} Foundation Model via Differential Mamba and Coordinate-Driven Spatial Embedding},
  author    = {Hong, Jiazhen and Mackellar, Geoffrey and Ghane, Soheila},
  booktitle = {NeurReps 2026: Symmetry and Geometry in Neural Representations (Proceedings Track)},
  year      = {2026}
}
```
