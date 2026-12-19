# SEAuAIS: A Self-Explainable Autoencoder for AIS-Based Maritime Anomaly Detection

[![CCDS](https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter)](https://cookiecutter-data-science.drivendata.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**Authors:** 
- Harald Vilhelm Skat-Rørdam [![ORCID](https://img.shields.io/badge/ORCID-0009--0002--6136--8207-green?logo=orcid)](https://orcid.org/0009-0002-6136-8207)
- Rune D. Kjærsgaard [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4029--6582-green?logo=orcid)](https://orcid.org/0000-0003-4029-6582) 
- Emil Hovad [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--3055--3522-green?logo=orcid)](https://orcid.org/0000-0003-3055-3522)
- Line K. H. Clemmensen [![ORCID](https://img.shields.io/badge/ORCID-0000--0001--5527--5798-green?logo=orcid)](https://orcid.org/0000-0001-5527-5798)

## Abstract

Maritime anomaly detection systems aim to harness data from the automatic identification system (AIS) to enable early detection and prevention of imminent safety risks. Many existing systems are not interpretable and are also not evaluated in remote and sparsely traversed waters. This makes it challenging for operators to understand, adapt, and apply them effectively. This work aims to address both these gaps in the literature by introducing *SEAuAIS*: A novel, flexible anomaly detection framework based on the foundation of a self-explainable autoencoder model that incorporates physical constraints. We evaluate the model on two cases: anomalous vessel behavior following a cable breach in the remote waters around Svalbard and a search and rescue (SAR) emergency in a high-traffic zone near Bornholm Island. For both regions, we outperform state-of-the-art methods at significantly reduced compute time.

## Key Features

- **Self-Explainable Anomaly Detection**: Uses pantypes to represent archetypical vessel behaviors
- **Joint Classification and Detection**: Simultaneously classifies vessel types and detects anomalies
- **Physics-Informed Learning**: Incorporates kinematic constraints for realistic vessel modeling
- **Cross-Region Generalizability**: Demonstrated transfer learning between different maritime areas
- **High Performance**: Inference time per trajectory: 0.01 ms
- **Open-Source Dataset**: Includes labeled anomalous trajectories from real incidents

## Getting Started

### Prerequisites

- Python 3.10+
- UV (recommended for fast, reproducible environment management) OR Conda/Mamba
- CUDA-compatible GPU (optional, for faster training)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://lab.compute.dtu.dk/harsk/seauais-ocean-engineering.git
   cd seauais-ocean-engineering
   ```

2. **Choose your environment manager:**

   **Option A: UV (recommended - faster and more reproducible):**
   ```bash
   # Prepare UV installer
   make setup_uv
   
   # For GPU users (auto-detects CUDA):
   make create_environment_uv_gpu
   
   # For CPU-only users:
   make create_environment_uv_cpu
   ```

   **Bash alternative (without make):**
   ```bash
   chmod +x ./uv_install.sh
   ./uv_install.sh
   # or CPU-only:
   # ./uv_install.sh --cpu-only
   ```

   **Option B: Conda/Mamba (legacy):**
   ```bash
   # Create environment (automatically detects GPU availability)
   make create_environment_conda
   ```

3. **Activate your environment:**
   ```bash
   # UV environments (both GPU and CPU):
   source .venv/bin/activate
   ```

   ```bash
   # Conda/Mamba environment:
   conda activate SEAuAIS
   ```

   **Note:** The installation creates appropriate lock files:
   - `SEAuAIS_gpu.lock` for GPU environments
   - `SEAuAIS_cpu.lock` for CPU-only environments

4. **Test environment setup:**
   ```bash
   make test_environment
   ```

### Environment Management

**Removing environments:**
```bash
# UV environments:
make remove_environment_uv

# Conda environments:
make remove_environment_conda
```

**Environment files:**
- `SEAuAIS_gpu.lock` - GPU environment lock file
- `SEAuAIS_cpu.lock` - CPU-only environment lock file  
- `environment.yml` - Conda/Mamba environment specification

**Reproducing environments:**
```bash
# Recreate GPU environment
./uv_install.sh

# Recreate CPU environment  
./uv_install.sh --cpu-only

# Or install directly from lock files:
make uv_gpu    # Install from SEAuAIS_gpu.lock
make uv_cpu    # Install from SEAuAIS_cpu.lock
```

**Installing packages with UV:**
```bash
# Add a package to the project
uv add package-name

# Add a package with specific version
uv add package-name==1.2.3

# Add development dependencies
uv add --dev pytest black

# Install all dependencies from pyproject.toml
uv sync

# Install from existing project lock file
uv sync --frozen
```

### Quick Start

1. **Setup environment:**
   ```bash
   # UV (recommended):
   make create_environment_uv_gpu  # or create_environment_uv_cpu
   source .venv/bin/activate
   
   # Conda/Mamba:
   make create_environment_conda
   conda activate SEAuAIS
   ```

2. **Prepare data (if not using pre-processed datasets):**
   ```bash
   # Preferred (Makefile)
   make data_download
   make data_preprocess

   # Bash alternative
   # python scripts/data/data_download.py config/data_config_Svalbard.json
   # python scripts/data/data_preprocessing.py config/data_config_Svalbard.json
   ```

3. **Train the model:**
   ```bash
   # Preferred (Makefile)
   make train_Svalbard

   # or
   make train_Bornholm

   # Bash alternative
   # python scripts/model/train_Svalbard.py
   # python scripts/model/train_Bornholm.py
   ```

4. **Run inference and analysis:**
   ```bash
   # Open the inference notebook for interactive analysis
   jupyter notebook scripts/results/ship_inference_grouped.ipynb
   ```

## Data Preparation

### Data Sources

The framework uses AIS data from two regions with publicly available datasets:

- **Svalbard**: Norwegian Kystdatahuset AIS data (2020-2022) - [DOI: 10.11583/DTU.28553462](https://doi.org/10.11583/DTU.28553462)
- **Bornholm**: AIS data from June-December 2021 - [DOI: 10.11583/DTU.c.6287841.v1](https://doi.org/10.11583/DTU.c.6287841.v1)

### Data Format

AIS trajectories are processed into 12-hour sequences with 2-minute sampling:
- **Features**: Latitude, Longitude, Speed Over Ground (SOG), Course Over Ground (COG)
- **Length**: 361 time points per trajectory
- **Classes**: Commercial, Fishing, Passenger, Service, Other

### Processing Pipeline (Optional)

If you need to process raw data instead of using the published datasets:

1. **Download raw data (Svalbard):**
   ```bash
   python scripts/data/data_download.py config/data_config_Svalbard.json
   ```

2. **Preprocess data (Svalbard):**
   ```bash
   python scripts/data/data_preprocessing.py config/data_config_Svalbard.json
   ```

## Model Training

### Training Commands

```bash
# Train SEAuAIS on Svalbard data
python scripts/model/train_Svalbard.py

# Train on Bornholm data
python scripts/model/train_Bornholm.py
```

### Training Details

- **Architecture**: VAE with encoder-decoder and parallel classification branch
- **Loss Components**: Reconstruction, KL-divergence, volumetric, kinematic constraints
- **Optimization**: Adam optimizer with learning rate scheduling
- **Hardware**: GPU training recommended (NVIDIA RTX 3090 used in experiments)

## Inference and Results

### Running Inference

Use the provided Jupyter notebook for inference and visualization:

```bash
# Open the inference notebook
jupyter notebook scripts/results/ship_inference_grouped.ipynb
```

### Performance Metrics

SEAuAIS achieves:
- **AUC**: 0.84 (Svalbard), 0.93 (Bornholm)
- **Recall**: 94% (Svalbard), 84% (Bornholm)
- **Inference Speed**: 0.012 ms per trajectory

## Model Architecture

![SEAuAIS Architecture](docs/images/SEAuAIS_illustration.png)

The SEAuAIS framework consists of:
- **🎯 Encoder**: Maps AIS trajectories to latent space representations
- **🧬 Pantypes**: Learnable archetypes for each vessel class (Commercial, Fishing, etc.)
- **🔄 Decoder**: Reconstructs trajectories for anomaly scoring  
- **🏷️ Classifier**: Predicts vessel type using similarity to pantypes

## Datasets

### 🏔️ Svalbard Dataset
- **Location**: 76.8°N-79.5°N, 7.9°E-17.2°E (Arctic waters)
- **Period**: 2020-2022  
- **Anomalies**: 16 labeled trajectories (cable breach incident)
- **DOI**: [10.11583/DTU.28553462](https://doi.org/10.11583/DTU.28553462)

### 🏝️ Bornholm Dataset  
- **Location**: 54.5°N-56°N, 13°E-16°E (Baltic Sea)
- **Period**: June-December 2021
- **Anomalies**: 25 labeled trajectories (Search and Rescue incident)
- **DOI**: [10.11583/DTU.c.6287841.v1](https://doi.org/10.11583/DTU.c.6287841.v1)

Both datasets include comprehensive vessel type annotations and real-world anomaly labels from maritime incidents.

## 💡 Examples

### Basic Training Example

```bash
# Full pipeline for Svalbard
make create_environment
make train_Svalbard
```

### Fine-tuning Example

```bash
# Fine-tune on different region
python scripts/model/train_Bornholm.py --pretrained models/best_model_Svalbard/last_epoch_model.pth
```

### Inference Example

Use the Jupyter notebook for inference and analysis.

## Project Organization

```
├── config/                     <- Configuration files
│   ├── Bornholm_model_config.json
│   ├── data_config_Bornholm.json
│   ├── data_config_Svalbard.json
│   └── Svalbard_model_config.json
│
├── data/
│   ├── external/               <- Third-party data
│   ├── interim/                <- Intermediate processed data
│   ├── processed/              <- Final datasets
│   │   ├── Bornholm/           <- Bornholm processed data
│   │   └── Svalbard_Full/      <- Svalbard processed data
│   └── raw/                    <- Original raw data
│
├── models/                     <- Trained models
│   ├── best_model_Bornholm/    <- Best Bornholm model
│   ├── best_model_Bornholm2/   <- Alternative Bornholm model
│   ├── best_model_Svalbard/    <- Best Svalbard model
│   └── best_model_Svalbard2/   <- Alternative Svalbard model
│
├── model_comparisons/          <- Baseline model implementations
│   ├── models/                 <- RVAE, VRNN, TrAISformer
│   ├── utils/                  <- Baseline utilities
│   └── inference_models.ipynb  <- Benchmarking notebook
│
├── reports/                    <- Generated reports and figures
│   ├── Bornholm/               <- Bornholm results
│   └── Svalbard/               <- Svalbard results
│
├── scripts/                    <- Command-line scripts
│   ├── data/                   <- Data processing scripts
│   ├── model/                  <- Training scripts
│   └── results/                <- Result generation scripts
│
├── src/                        <- Source code
│   ├── data_utils/             <- Data utilities
│   ├── inference_utils/        <- Inference and plotting
│   ├── model_utils/            <- Model handling
│   └── SEAuAIS/                <- Core SEAuAIS implementation
│
├── environment.yml             <- Conda environment
├── pyproject.toml              <- Project configuration
├── requirements.txt            <- Python dependencies
├── uv_install.sh               <- UV environment installer
├── uv.lock                     <- UV GPU lock file
├── uv_cpu.lock                 <- UV CPU lock file
├── Makefile                    <- Convenience commands
└── test_environment.py         <- Environment test script
```

## 📄 Citation

If you use SEAuAIS in your research, please cite:

```bibtex
@article{SKATRORDAM2025,
title = {SEAuAIS: A self-explainable autoencoder with AIS-based maritime anomaly detection},
journal = {Ocean Engineering},
volume = {341},
pages = {122656},
year = {2025},
issn = {0029-8018},
doi = {https://doi.org/10.1016/j.oceaneng.2025.122656},
url = {https://www.sciencedirect.com/science/article/pii/S002980182502339X},
author = {Harald Vilhelm Skat-Rørdam and Rune D. Kjærsgaard and Emil Hovad and Line K.H. Clemmensen},
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This work was partially funded by the Danish Defense.

