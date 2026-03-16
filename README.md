# Crop Yield Forecasting

Multi-output crop yield forecasting using environmental and geographical tabular data. Given a country's environmental conditions in year *t*, the model predicts yields for 100 crop types in year *t+1*.

Achieved **R² = 0.835** and **0.921 average correlation** on held-out future data using a deep MLP with PCA-based dimensionality reduction.

---

## Problem

Agricultural planning depends on reliable yield forecasts. This project frames the problem as a **multi-output regression task**: predict next-year crop yields for 151 countries across 100 crop types, using only current-year environmental measurements.

The key challenge is temporal — the model must generalise to future years it has never seen during training, requiring careful data splits and preprocessing to prevent leakage.

---

## Dataset

The dataset combines 17 environmental and geographical data sources, merged into a single tabular format:

| Category | Features |
|---|---|
| Soil moisture | 4 depth levels (0–10, 10–40, 40–100, 100–200 cm) |
| Soil temperature | 4 depth levels |
| Rainfall & snowfall | Precipitation measurements |
| Evaporation & transpiration | Water cycle indicators |
| Plant canopy interception | Vegetation water storage |
| Terrestrial water storage | Total water column |
| Land cover | 17 land-use class percentages |
| Country & year | Geographic and temporal identifiers |

Monthly measurements were aggregated to mean, min, and max statistics per country per year, yielding **523 raw features** across **1,812 country-year instances** covering 151 countries.

---

## Approach

### Preprocessing Pipeline

1. **Shape alignment** — land cover data aligned to a shared lat/lon grid via boolean masking
2. **Country assignment** — environmental data points mapped to countries using Euclidean distance to country centroids with radius thresholds
3. **Missing value handling** — linear interpolation applied to NaN values in soil moisture and terrestrial water storage
4. **Temporal alignment** — input year *t* merged with yield targets for year *t+1*; 2010 inputs excluded (no 2009 data available)
5. **Land cover encoding** — top-3 dominant land classes per country encoded as binary features
6. **One-hot encoding** — country identity encoded for geographic context
7. **Chronological split** — 70% train / 10% validation / 20% test, sorted by year to prevent data leakage
8. **Standardisation** — `StandardScaler` fitted on training data only, applied to validation and test sets

### Dimensionality Reduction

- **Variance thresholding** — features with variance < 0.01 removed
- **PCA** — applied to retain 90% of explained variance, reducing the feature space from ~500+ to a compact set of principal components

### Model

A **multi-output MLP** implemented in PyTorch, predicting all 100 crop yields simultaneously in a single forward pass:

```
Input (PCA components)
    → Linear(2048) → ReLU → Dropout(0.2)
    → Linear(1024) → ReLU → Dropout(0.2)
    → Linear(512)  → ReLU → Dropout(0.2)
    → Linear(100 crop outputs)
```

The multi-output design allows the model to exploit correlations between crop yields during training.

**Training configuration:**

| Hyperparameter | Value |
|---|---|
| Learning rate | 0.0001 |
| Batch size | 32 |
| Max epochs | 1800 |
| Early stopping patience | 60 |
| Dropout rate | 0.2 |
| Optimiser | Adam |
| Loss function | MSE |

---

## Results

Three model configurations were evaluated systematically:

| Model | Hidden Layers | Epochs | R² | RMSE | Avg. Correlation |
|---|---|---|---|---|---|
| 1 | [512, 256, 128] | 600 | 0.749 | 2,299.13 | 0.878 |
| 2 | [512, 512, 256] | 1800 | 0.810 | 2,001.34 | 0.918 |
| **3 (final)** | **[2048, 1024, 512]** | **1800** | **0.835** | **1,783.09** | **0.921** |

Increasing model capacity improved R² by **11.5%** over the baseline. Loss curves confirmed effective generalisation — validation loss stabilised without divergence, and no overfitting was observed.

---

## Repository Structure

```
crop-yield-forecasting/
├── crop_yield_forecasting.ipynb   # Full pipeline: EDA, preprocessing, training, evaluation
└── README.md
```

> **Note:** The dataset is not included in this repository. The notebook expects CSV files for each environmental variable plus country centroid and yield data. Update the `path` variable in the notebook to point to your local data directory.

---

## Requirements

```
torch
pandas
numpy
scikit-learn
matplotlib
```

Install with:

```bash
pip install torch pandas numpy scikit-learn matplotlib
```

---

## Key Techniques

- Time-series-aware chronological data splitting to prevent leakage
- Multi-source tabular data merging and geographic mapping via centroid distance
- PCA-based dimensionality reduction preserving 90% variance
- Multi-output regression with simultaneous prediction across 100 crop types
- Early stopping with patience-based convergence monitoring
- Systematic hyperparameter comparison across model configurations
