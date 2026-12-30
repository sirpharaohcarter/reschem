# reschem

Molecular property predictor that focuses on Blood-Brain Barrier Permeability (BBBP)

Uses 2D Molecular Structural Images to fine tune a ResNet-18 model, compares it to other trained models and highlights the important regions and features for each prediction

**ResNETS + Resonance**

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Tasks](#tasks)
- [Images](#images)

## Features

- **Scaffold Splits**
- **Structure Safe Images**
- **Resnet-18 Classification**
- **Fingerprint Comparison**
- **Grad-CAM**

## Project Structure

```text
reschem/
├── code/
│   ├── mscaffold.py      # SMILES cleaning, deduplication, and 80/20 Murcko scaffold split
│   └── bbbp_dataset.py   # 224x224 MolToImage rendering, caching, augmentations, DataLoaders
├── data/                 # Raw BBBP CSV and generated train/val scaffold CSVs
└── cache/                # Cached 224x224 molecular PNGs
```

## Tasks

- tbd
    - Train Morgan Fingerprint (ECFP4) & Compare to ResNet-18
    - Create Grad-CAM Heatmaps & Analyze Errors
    - Possible demo ¯\\\_(ツ)\_/¯

- done
    - Imported data
    - Cleaned date & Organized using Bemis-Murcko Scaffold splitting
    - Complete and verify BBBPDataset
    - Fine-tune ResNet-18

## Images
<table>
  <tr>
    <td valign="top">
      <ul>
        <li><b>Promethazine</b>
          <ul style="margin: 0; line-height: 2.2;">
            <li>10-[2-(dimethylamino)propyl]-10H-phenothiazine</li>
            <li>Blood-Brain Barrier Permeable!</li>
            <li>Lipophilic Antihistamine</li>
            <li>Prescription Only (random fact)</li>
          </ul>
        </li>
      </ul>
    </td>
    <td valign="top">
      <img src="images/mol_142.png" alt="Promethazine 224x224 molecular structure" width="224">
    </td>
  </tr>
</table>