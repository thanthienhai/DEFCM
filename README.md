# Deep Embedded Fuzzy Clustering Models (DEFCM)

A comprehensive implemented framework for advanced fuzzy and deep clustering algorithms. This project provides a modular, refactored codebase to experiment with and compare various clustering techniques, ranging from classical methods to state-of-the-art deep embedded models.

## 🚀 Features

*   **Deep Learning Integration**: Utilizes Autoencoders for dimensionality reduction and latent feature extraction (DEKM, FDEKM).
*   **Fuzzy & Possibilistic Logic**: Advanced models (FCM, PFCM, CFCM) that handle uncertainty and overlapping clusters effectively.
*   **Attention Mechanisms**: **A-FDEKM** (Attentive Fuzzy Deep Embedded K-Means) incorporates attention to weight features dynamically.
*   **Modular Design**: Clean architecture separating data loading, model definition, algorithm logic, and evaluation metrics.

## 📦 Supported Algorithms

| Algorithm | Type | Description |
| :--- | :--- | :--- |
| **DEKM** | Deep | Deep Embedded K-Means |
| **FDEKM** | Deep + Fuzzy | Fuzzy Deep Embedded K-Means |
| **A-FDEKM** | Deep + Fuzzy + Attention | Attentive Fuzzy Deep Embedded K-Means |
| **PFCM** | Fuzzy + Possibilistic | Possibilistic Fuzzy C-Means |
| **CFCM** | Fuzzy | Collaborative Fuzzy C-Means |
| **FCM** | Fuzzy | Fuzzy C-Means (Baseline) |
| **DBSCAN** | Density | Density-Based Spatial Clustering (Baseline) |
| **K-Means** | Hard | Standard K-Means (Baseline) |

## 🛠️ Installation

### Prerequisites
*   Python 3.9+
*   Recommended: CUDA-capable GPU (optional, but speeds up deep learning models)

### Setup
1.  **Create a virtual environment** (Recommended):
    ```bash
    python -m venv .venv
    
    # Windows
    .\.venv\Scripts\activate
    
    # Linux/MacOS
    source .venv/bin/activate
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🏃 Usage

### Run All Experiments
The primary entry point for the project is `main.py`. This script will orchestrate the execution of all configured algorithms across multiple datasets (USPS, E-commerce, Country, Abalone).

```bash
python main.py
```

### Output
*   **Console**: Real-time progress bars and metric summaries.
*   **CSV Report**: ALL results are aggregated and saved to **`new_output.csv`** in the project root.
    *   Metrics include: `Silhouette`, `Calinski-Harabasz`, `Davies-Bouldin`, `PCI`, `FHV`, `XBI`, etc.

## 📂 Project Structure

```text
DEFCM/
├── main.py                     # PRIMARY ENTRY POINT
├── fuzzy_clustering/           # Core Package
│   ├── algorithms/             # Implementation of DEKM, FDEKM, PFCM, etc.
│   ├── data/                   # Data loaders (USPS, Country, etc.)
│   ├── models/                 # PyTorch Autoencoder models
│   ├── metrics/                # Evaluation implementations
│   └── utils/                  # Helper functions
├── tools/                      # External/Custom metric tools (pci.py, fhv.py)
├── new_output.csv              # Generated results file
└── requirements.txt            # Project dependencies
```