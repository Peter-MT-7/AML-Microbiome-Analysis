# AML-Microbiome-Analysis
AML Microbiome Analysis
# AML-Microbiome-Analysis

**Gut Microbiome-Based Machine Learning Analysis for Acute Myeloid Leukemia (AML)**

## Overview

This repository contains the computational workflows and analysis scripts developed for investigating gut microbiome alterations associated with acute myeloid leukemia (AML).

The study integrates gut microbiome metagenomic data, multi-dimensional microbial feature profiling, machine learning approaches, and functional interpretation to identify potential microbiome-based biomarkers for AML diagnosis.

The primary objectives are to characterize AML-associated gut microbial alterations, evaluate the diagnostic potential of microbial features, and explore potential biological mechanisms underlying the relationship between gut microbiota and AML.

## Research Objectives

- **Microbiome characterization:** Identify differences in gut microbial composition and functional profiles between AML patients and healthy controls.
- **Multi-dimensional analysis:** Investigate microbial features at species and gene levels, as well as their combined profiles.
- **Machine learning:** Develop and evaluate classification models for distinguishing AML patients from healthy controls.
- **Model interpretation:** Identify important microbial features using SHAP-based feature interpretation.
- **Cross-cohort validation:** Assess model robustness and generalizability across independent cohorts and multiple validation strategies.
- **Functional investigation:** Explore the biological relevance of key microbial genes, particularly those involved in arginine biosynthesis.
- **Experimental validation:** Integrate qRT-PCR and Sanger sequencing results to validate selected microbial gene candidates.

## Repository Structure

```text
AML-Microbiome-Analysis/
│
├── README.md
│
├── data/
│   └── Input datasets and metadata
│
├── preprocessing/
│   └── Data preprocessing and normalization
│
├── batch_correction/
│   └── Cross-cohort batch effect correction
│
├── differential_analysis/
│   └── Differential microbial abundance analysis
│
├── machine_learning/
│   └── Model construction and evaluation
│
├── validation/
│   └── Cross-cohort and external validation
│
├── interpretation/
│   └── SHAP analysis and feature interpretation
│
└── visualization/
    └── Statistical analysis and figure generation
```

*Note: The directory structure may be updated as the project develops.*

## Analytical Workflow

### 1. Data Preprocessing

Raw metagenomic profiling data are processed to generate microbial abundance matrices and corresponding sample metadata.

The preprocessing workflow includes:
- Sample identification and metadata integration.
- Quality control and feature filtering.
- Relative abundance calculation.
- Feature matrix preparation for downstream analyses.

### 2. Batch Effect Correction

To minimize technical variation among independent metagenomic cohorts, batch correction is performed using MMUPHin.

The corrected microbial abundance profiles are subsequently used for downstream statistical analyses and machine learning.

### 3. Differential Microbiome Analysis

Differential microbial features are investigated to characterize AML-associated alterations.

Analyses include microbial species and gene-level abundance comparisons, together with functional annotation and pathway interpretation.

### 4. Machine Learning Model Construction

Multiple machine learning algorithms are implemented to evaluate the diagnostic potential of gut microbiome features.

The evaluated models include:

- Logistic Regression (LR)
- Random Forest (RF)
- Extreme Gradient Boosting (XGBoost)
- Feedforward Neural Network (FNN)

Model performance is primarily evaluated using the area under the receiver operating characteristic curve (AUC).

### 5. Model Validation

To assess model robustness and generalizability, multiple validation strategies are implemented:

- Internal cross-validation.
- Cohort-to-cohort (C2C) validation.
- External validation.
- Leave-one-cohort-out (LOCO) validation.

### 6. Model Interpretation

SHAP (SHapley Additive exPlanations) is used to interpret model predictions and identify important microbial features associated with AML classification.

### 7. Functional and Experimental Validation

Key microbial genes are further investigated through functional annotation and pathway analysis.

Particular attention is given to argE, which encodes acetylornithine deacetylase and is involved in arginine biosynthesis.

Selected microbial gene candidates are further evaluated using qRT-PCR and Sanger sequencing.

## Software and Dependencies

The analyses primarily use R and Python.

**R packages**
- MMUPHin
- vegan
- ggplot2
- dplyr
- tidyr
- STAMP (for differential analysis, where applicable)

**Python packages**
- pandas
- numpy
- scikit-learn
- xgboost
- imbalanced-learn
- tensorflow
- shap
- matplotlib
- seaborn

Specific software versions and dependencies will be provided in the corresponding environment configuration files.

## Reproducibility

All analysis scripts are organized according to their corresponding analytical steps.

Users are encouraged to configure the required software environments and prepare the input abundance matrices and metadata before running the analysis.

Detailed instructions for individual scripts will be added as the repository is updated.

## Data Availability

The analyses utilize publicly available metagenomic datasets from independent sequencing cohorts.

Please refer to the associated scientific publication for accession numbers, sample information, and data availability details.

No individual-level sensitive clinical information should be uploaded to this public repository.

## Citation

If you use this repository or its analytical workflows in your research, please cite the associated publication:

**[The manuscript citation will be added upon publication.]**

## License

The licensing terms for this repository will be specified upon release.

## Contact

For questions regarding the analytical workflows or computational implementation, please open a GitHub Issue or contact the corresponding author of the associated study.
