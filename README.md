# Physics-Gated Streaming Multi-Task Speech Front-End

This repository contains the data-driven evaluation pipeline and visualization code for the paper **"Physics-Gated Streaming Multi-Task Speech Front-End for Reliability-Weighted Teleconference Affect Aggregation"**.

## Overview
Teleconference audio is often corrupted by echo, reverberation, and non-stationary noise, making paralinguistic inference challenging. This project implements the evaluation and visualization pipeline for a proposed streaming multi-task front-end. The system utilizes a shared causal time-frequency backbone with heads for:
* Speech enhancement
* Streaming CTC alignment
* Acoustic event detection
* Affect estimation

The architecture features a physics gate driven by microphone-far-end coherence, conservative noise-floor SNR tracking, and delayed event posteriors to regulate cross-task fusion and produce frame-level reliability weights. 

## Repository Structure
* `main.py`: The main entry point. Executes the full pipeline, generating all tables and figures, and merging tabular results into a single JSON.
* `config.py`: Contains global configurations, directory setups, IEEE style definitions, and static table exports.
* `plot_static.py`: Generates the architecture diagram, STFT spectrograms (Figure 1), and dynamic enhancement metrics (Figure 2).
* `analysis_pipeline.py`: Handles the data-driven analysis of teleconference earnings calls. It computes corpus statistics, reliability metrics, cross-modal affect structures (Figure 3), and downstream volatility benchmarks (Figure 4).

## Installation & Requirements
To run the pipeline, ensure you have Python 3 installed along with the following dependencies:
* `numpy`
* `pandas`
* `matplotlib`
* `seaborn`
* `scipy`

Install them via pip:
```bash
pip install numpy pandas matplotlib seaborn scipy

## Usage
Run the main script to execute the complete evaluation and plotting pipeline:

```bash
python main.py
```

### Data Requirements
The pipeline expects the primary dataset file `emovoice_transcript_emotion_per_segment.csv` to be located in the `data/` directory. If the file is not found, the script will automatically generate a simulated fallback dataset to ensure the pipeline runs successfully and generates the corresponding figures.

## Outputs
All outputs are formatted to meet publication standards and will be saved in the `results/` directory:
* **Figures**: Saved as both high-resolution PNG (600 dpi) and PDF files.
    * `Figure_1_Architecture_and_Evaluation`
    * `Figure_2_Enhancement_Performance_Metrics`
    * `Figure_3_Cross_Modal_Affect_Structure`
    * `Figure_4_Benchmarks_Sensitivity_Masking`
* **Tables**: Saved as individual CSV files in `results/tables/` and compiled into `results/all_tables.json`.
    * **Tables 1-4**: Static system configurations and model size parameters.
    * **Table 5**: Corpus Statistics.
    * **Table 6**: Enhancement Metrics.
    * **Table 7**: Affect Reliability Metrics.

## Reference and Data Availability
The dataset and reference inference pipeline associated with this work are accessible via DOI at `https://doi.org/10.57967/hf/7868`.