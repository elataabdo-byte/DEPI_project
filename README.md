<div align="center">

# Sentinel Vision

### AI-Powered Predictive Monitoring Platform

*Industrial AI · Predictive Maintenance · Intelligent Monitoring · Equipment Diagnostics*

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM%20Autoencoder-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-Not%20yet%20specified-lightgrey)

</div>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Capabilities](#2-key-capabilities)
3. [Supported Industrial Datasets](#3-supported-industrial-datasets)
4. [System Architecture](#4-system-architecture)
5. [Multi-Stage Pipeline](#5-multi-stage-pipeline)
6. [Streaming Architecture](#6-streaming-architecture)
7. [End-to-End Workflow](#7-end-to-end-workflow)
8. [Project Structure](#8-project-structure)
9. [Technology Stack](#9-technology-stack)
10. [Dashboard](#10-dashboard)
11. [Installation and Setup](#11-installation-and-setup)
12. [Model Evaluation and Performance](#12-model-evaluation-and-performance)
13. [Implementation Status](#13-implementation-status)
14. [Limitations and Future Improvements](#14-limitations-and-future-improvements)
15. [Contributors](#15-contributors)
16. [License](#16-license)

---

## 1. Project Overview

**Sentinel Vision** (Sentinel) is an AI-powered predictive monitoring and maintenance platform. It analyzes industrial sensor data, detects abnormal operating behavior, identifies potential failure scenarios, diagnoses equipment conditions, estimates Remaining Useful Life (RUL), and provides maintenance recommendations.

Rather than being a single model or a single application, Sentinel is an integrated platform that turns raw industrial telemetry into actionable maintenance insights through a structured, multi-stage processing pipeline. It combines:

- Data engineering and preparation
- Deep-learning-based anomaly detection
- Fault diagnosis
- Intelligent maintenance (RUL estimation and SOP recommendations)
- Streaming simulation through dataset replay
- Interactive visualization through a Streamlit dashboard

---

## 2. Key Capabilities

| Capability | Description | Stage |
|---|---|---|
| **Data preparation** | Loading, cleaning, missing-value handling, sensor feature selection, windowing, time-based splitting, baseline analysis | Stage 1 |
| **Anomaly detection** | LSTM Autoencoder with reconstruction-error thresholding | Stage 2 |
| **Scenario identification** | Identification of abnormal scenarios from detection output | Stage 2 |
| **Fault diagnosis** | Mapping detected scenarios to structured diagnostic results | Stage 3 |
| **RUL estimation** | Estimation based on reconstruction-error trends | Stage 4 |
| **SOP recommendations** | SOP resolution backed by a structured Knowledge Base | Stage 4 |
| **Simulated streaming** | Row-by-row dataset replay with a rolling buffer | Streaming |
| **Interactive dashboard** | Streamlit interface for monitoring and presentation | Application |
| **Email alerting** | HTML and plain-text alerts via Brevo API or Gmail SMTP | Stage 5 |

> **Note:** Components are labeled according to their documented status. See [Implementation Status](#13-implementation-status) for the distinction between implemented, proposed, and planned functionality.

---

## 3. Supported Industrial Datasets

Sentinel currently supports three industrial application domains. Each has an independent JSON configuration and a dedicated output directory.

| Dataset | Application Domain | Configuration | Output Directory |
|---|---|---|---|
| Water Pump | Industrial water pump monitoring | `configs/pump.json` | `out/pump/` |
| Hydroponic IoT | IoT sensor monitoring | `configs/iot.json` | `out/iot/` |
| Metro | Metro equipment monitoring | `configs/metro.json` | `out/metro/` |

### Why dataset-specific configurations matter

Industrial environments differ in sensor structure, sampling behavior, noise characteristics, and operating context. Sentinel keeps these differences out of the processing code by externalizing them into one JSON configuration per dataset. This allows the same pipeline stages to be applied to different monitoring environments, and keeps each dataset's artifacts isolated under its own `out/` subdirectory.

### Sensors in the diagnostic outputs

| Dataset | Sensors | Windows | Period covered |
|---|---|---|---|
| Water Pump | 51 (`sensor_*`) | 3,171 | 2018-06-26 to 2018-08-31 |
| Hydroponic IoT | 6: `pH`, `TDS`, `water_level`, `DHT_temp`, `DHT_humidity`, `water_temp` | 262 | 2023-12-25 to 2023-12-26 |
| Metro (air compressor) | 7: `TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`, `Motor_current` | 20,051 | 2020-06-04 to 2020-09-01 |

> These figures describe the diagnostic output files, not the full raw datasets.

---

## 4. System Architecture

Sentinel follows a modular, multi-stage architecture. Each stage has a clearly defined responsibility, and shared utilities (configuration, data contracts, paths, I/O) live in a common package.

```mermaid
flowchart TB
    subgraph DATA["Data Layer"]
        D1[("Water Pump")]
        D2[("Hydroponic IoT")]
        D3[("Metro")]
        CFG["Dataset Configurations<br/>configs/*.json"]
    end

    subgraph CORE["Processing Core  (src/)"]
        COMMON["common<br/>config · contracts · paths · io"]
        S1["Stage 1<br/>Data Preparation"]
        S2["Stage 2<br/>Anomaly Detection"]
        S3["Stage 3<br/>Fault Diagnosis"]
        S4["Stage 4<br/>Intelligent Maintenance"]
        S5["Stage 5<br/>Email Alerts"]
        STREAM["streaming<br/>Rolling Buffer · Replay"]
    end

    OUT[("Stage Outputs<br/>out/pump · out/iot · out/metro")]
    UI["Streamlit Dashboard<br/>APP/application.py"]
    CLI["main.py"]

    D1 --> S1
    D2 --> S1
    D3 --> S1
    CFG --> S1
    COMMON -.-> S1
    COMMON -.-> S2
    COMMON -.-> S3
    COMMON -.-> S4
    S1 --> S2 --> S3 --> S4
    S4 --> S5
    S1 --> OUT
    S2 --> OUT
    S3 --> OUT
    S4 --> OUT
    D1 --> STREAM
    STREAM --> UI
    OUT --> UI
    CLI --> S1
    S5 -.-> UI
```

---

## 5. Multi-Stage Pipeline

### Stage 1 – Data Preparation

Prepares raw datasets for modeling.

- Dataset loading
- Data cleaning and missing-value handling
- Column exclusion
- Sensor feature selection
- Time-based windowing
- Time-based data splitting **with a gap** between splits
- Baseline generation and analysis

### Stage 2 – Anomaly Detection

Detects deviations from normal equipment behavior using an **LSTM Autoencoder**.

- Sequence-based processing of windowed sensor data
- Reconstruction error calculation
- Threshold-based anomaly detection
- Abnormal scenario identification

**Role of reconstruction error:** the autoencoder learns to reconstruct windows of normal operating behavior. When an input window deviates from what the model learned as normal, the reconstruction is poor and the error increases. Comparing this error against a threshold flags the window as anomalous.

### Stage 3 – Fault Diagnosis

Turns detection output into maintenance-relevant information.

- Diagnosis logic
- Scenario-to-diagnosis mapping
- Interpretation of detected abnormal scenarios
- Structured diagnostic results

Stage 2 answers *"is something abnormal?"*. Stage 3 translates the detected scenario into a diagnostic result that a maintenance engineer can act on.

### Stage 4 – Intelligent Maintenance

Produces maintenance recommendations for dashboard consumption.

- **RUL estimation** (`rul_predictor.py`), using reconstruction-error trend analysis according to the documented project design
- **SOP query and result schemas** (`schemas.py`)
- **SOP resolution and decision logic** (`sop_resolver.py`)
- **Knowledge Base integration**, where the Knowledge Base is a structured source of maintenance procedures and equipment-related information
- **SOP results integration and aggregation** (`sop_integration.py`, `build_sop_results.py`)

### Stage 5 – Alerts and Presentation

`APP/mailer.py` builds and sends maintenance alert emails. The dashboard calls it automatically.

- **Providers:** Brevo Transactional Email API and Gmail SMTP, with fallback to the other provider if the first fails
- **Content:** culprit sensor, current reading, anomaly contribution, estimated RUL, risk level, first three SOP steps, safety note, and dashboard link
- **Format:** HTML plus plain text, themed per dataset, with the anomaly-timeline chart attached as PNG when `kaleido` is installed
- **Trigger:** when a dataset is loaded and a recipient email is entered on the landing page, the dashboard sends one alert (Critical windows first, otherwise Warning). Duplicate sends are prevented within a session.

The Streamlit application (`APP/application.py`) provides the interactive monitoring interface.

---

## 6. Streaming Architecture

Sentinel includes streaming components that support sequential monitoring.

| Component | File | Responsibility |
|---|---|---|
| Rolling Buffer | `src/streaming/rolling_buffer.py` | Maintains the most recent rows or windows |
| Dataset Replay | `src/streaming/replay.py` | Simulates sequential data arrival by replaying a historical dataset row by row |
| Pipeline coordination | `src/pipeline.py` | Coordinates sequential processing |

> **Scope:** The current approach is **dataset replay (simulated streaming)**. It demonstrates the platform's monitoring workflow on historical data. It is **not** verified live industrial IoT streaming.

```mermaid
flowchart LR
    H[("Historical Dataset")] --> R["Dataset Replay<br/>row-by-row"]
    R --> B["Rolling Buffer<br/>most recent rows / windows"]
    B --> P["Streaming Pipeline<br/>sequential processing"]
    P --> M["LSTM Autoencoder<br/>Reconstruction Error"]
    M --> A["Anomaly Detection<br/>& Diagnosis"]
    A --> D["Streamlit Dashboard"]
```

---

## 7. End-to-End Workflow

**Industrial Datasets → Dataset Configuration → Data Preparation → Feature Selection and Windowing → LSTM Autoencoder → Reconstruction Error Analysis → Anomaly Detection → Scenario Identification → Fault Diagnosis → RUL Estimation and SOP Resolution → Monitoring Dashboard and Email Alerts**

```mermaid
flowchart LR
    A["Industrial<br/>Datasets"] --> B["Dataset<br/>Configuration"]
    B --> C["Stage 1<br/>Data Preparation"]
    C --> D["Feature Selection<br/>& Windowing"]
    D --> E["Stage 2<br/>LSTM Autoencoder"]
    E --> F["Reconstruction<br/>Error Analysis"]
    F --> G["Anomaly Detection<br/>& Scenario Identification"]
    G --> H["Stage 3<br/>Fault Diagnosis"]
    H --> I["Stage 4<br/>RUL & SOP Resolution"]
    I --> J["Monitoring<br/>Dashboard"]
    I --> K["Email Alerts<br/>(Stage 5)"]
```

---

## 8. Project Structure

```text
DEPI_project/
│
├── configs/                  # One JSON configuration per dataset
│   ├── pump.json
│   ├── iot.json
│   └── metro.json
│
├── src/                      # ML pipeline stages
│   ├── common/               # Shared configuration, contracts, paths, I/O
│   ├── stage1/               # Data preparation
│   ├── stage2/               # LSTM Autoencoder and anomaly detection
│   ├── stage3/               # Fault diagnosis
│   ├── stage4/               # RUL estimation, SOP resolution, knowledge base
│   ├── streaming/            # Rolling buffer and dataset replay
│   └── pipeline.py           # Runs the pipeline on all datasets
│
├── APP/                      # Streamlit application
│   ├── application.py        # Dashboard entry point
│   ├── mailer.py             # Email alerts (Brevo / Gmail SMTP)
│   ├── data_utils.py         # Dataset detection and preparation
│   ├── results_loader.py     # Loads pipeline results and SOP documents
│   ├── theme.py              # Styling and chart theme
│   ├── faiss_retriever.py    # Optional semantic SOP search
│   └── static/videos/        # Intro clips per dataset
│
├── out/                      # Per-dataset outputs
│   ├── pump/
│   ├── iot/
│   └── metro/
│
├── main.py                   # Runs pipeline, then dashboard
└── requirements.txt
```

| Directory | Responsibility |
|---|---|
| `configs/` | Dataset-specific JSON configuration |
| `src/` | Pipeline stages 1 to 4, shared utilities, streaming components |
| `APP/` | Dashboard, email alerts, and presentation code |
| `out/` | Generated artifacts, separated per dataset |

> The location of `data_utils.py`, `results_loader.py`, `theme.py`, and `faiss_retriever.py` is inferred from the imports in `application.py`. Adjust this tree to match your repository.

---

## 9. Technology Stack

Based on the project's `requirements.txt` and the imports in `APP/`:

| Category | Technologies |
|---|---|
| Programming and Data Processing | Python, NumPy, Pandas |
| Machine Learning and Deep Learning | TensorFlow (LSTM Autoencoder), scikit-learn |
| Scientific Computing | SciPy |
| Data Storage and Serialization | PyArrow, Joblib |
| Visualization | Matplotlib, Plotly |
| Application Interface | Streamlit |
| Optional features | `kaleido` (PNG export, email chart attachment), `faiss-cpu` and `sentence-transformers` (semantic SOP search) |
| Email | Brevo API, Gmail SMTP |

---

## 10. Dashboard

The Streamlit dashboard (`APP/application.py`) is the main user-facing interface.

**Flow:** landing page (upload a CSV, enter an alert email) → dataset auto-detected (Metro, Pump, or Hydroponics) → short intro video → dashboard. Demo data can be loaded from the sidebar. Light and dark themes are available.

The sidebar offers two workspaces:

| Workspace | Content |
|---|---|
| **Technician View** | Tabs: **Key insights** (anomaly timeline and sensor drift heatmap, each with auto-generated explanation), **Diagnosis & SOP** (selected window, anomaly score, estimated RUL, root-cause sensor, anomaly table, recommended SOP, semantic SOP search), **Data** (full table with CSV download) |
| **Engineer & Scientist View** | Health banner, anomaly score timeline, ROC curve, confusion matrix with metrics, top alerting sensors, sensor drift heatmap, score-vs-sensor scatter, score box plot, status per period, score histogram, data table, recommended action |

Other features:

- Summary cards: windows checked, healthy windows, alerts, average machine health
- ROC curve and confusion matrix only appear when the file has ground-truth labels (not the case for IoT)
- SOP search uses FAISS retrieval when available, with keyword matching as fallback
- Charts can be exported as PNG or as a ZIP (requires `kaleido`)

### Dashboard Preview

> Screenshots are not yet added. Place images in `docs/screenshots/` and reference them here.

---

## 11. Installation and Setup

### Prerequisites

- Python 3 (exact supported version: **Not yet documented**)
- `pip`
- Git

### Clone the repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### Create and activate a virtual environment

```bash
python -m venv venv
```

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configuration

Each dataset is configured through its own JSON file in `configs/` (`pump.json`, `iot.json`, `metro.json`). Configuration parameters are **Not yet documented**.

### Email alerts

Set these as environment variables, or as Streamlit secrets in `.streamlit/secrets.toml`:

| Setting | Purpose |
|---|---|
| `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD` | Gmail SMTP (requires a Google App Password) |
| `BREVO_API_KEY`, `BREVO_SENDER_EMAIL` | Brevo API |
| `BREVO_SENDER_NAME`, `BREVO_REPLY_TO_EMAIL` | Optional sender name and reply address |
| `EMAIL_PROVIDER` | `auto` (default), `gmail`, or `brevo` |
| `DASHBOARD_URL` | Optional dashboard link included in alerts |
| `SENTINEL_OUTPUT_BASE` | Folder holding pipeline outputs (set automatically by `main.py`) |

Only one provider is required. **Never commit credentials:** add `.streamlit/secrets.toml` to `.gitignore`.

### Dataset preparation

Dataset file locations and expected formats are **Not yet documented**. In the dashboard, any CSV of a supported dataset (raw data, diagnosis, SOP, or RUL) is recognized automatically.

### Run the project

```bash
python main.py                    # run the pipeline, then launch the dashboard
python main.py --skip-pipeline    # launch the dashboard only
python main.py --pipeline-only    # run the pipeline only
```

`main.py` runs `src/pipeline.py` on all datasets (`iot`, `metro`, `pump`), then starts `APP/application.py` with Streamlit. It sets `SENTINEL_OUTPUT_BASE` to the `out/` folder so the dashboard finds the results.

To run the dashboard directly:

```bash
streamlit run APP/application.py
```

The dashboard reads each dataset's results from `out/<dataset>/11_diagnosis/<dataset>_diagnosis.csv`. Metro also uses `metro_diagnosis.csv` and `metro_scenarios_test.csv` for root-cause and scenario details.

---

## 12. Model Evaluation and Performance

Sentinel's detection quality depends on the following concepts:

- **Reconstruction error:** the primary signal for deviation from normal behavior.
- **Threshold-based detection:** the threshold trades off sensitivity against false alarms.
- **False positives and false negatives:** false positives cause unnecessary maintenance attention; false negatives mean missed faults.
- **Precision, Recall, and F1-score:** appropriate metrics where labeled data is available.
- **Dataset-specific evaluation:** each dataset has different characteristics, so results should be reported per dataset.

### Window-level results

Computed from the diagnostic output files by comparing `prediction` with the ground-truth label `gt`.

| Dataset | Windows | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| Water Pump | 3,171 | 279 | 55 | 9 | 2,828 | 83.5% | 96.9% | 89.7% |
| Metro | 20,051 | 624 | 1,093 | 3 | 18,331 | 36.3% | 99.5% | 53.2% |

- **Water Pump:** detects most labeled anomalous windows, with a false positive rate of 1.9%.
- **Metro:** recall is very high, but most alerts are false positives (false positive rate 5.6%). Threshold tuning is a priority.
- **Hydroponic IoT:** no ground-truth labels, so precision and recall cannot be computed. 10 of 262 windows were flagged.

---

## 13. Implementation Status

| Component | Status |
|---|---|
| Stage 1 – Data Preparation | Documented in project structure |
| Stage 2 – LSTM Autoencoder anomaly detection | Documented in project structure |
| Stage 3 – Fault Diagnosis | Documented in project structure |
| Stage 4 – RUL estimation, SOP resolution, Knowledge Base | Documented in project structure |
| Streaming (rolling buffer, dataset replay) | Simulated streaming only |
| Streamlit dashboard | Implemented (`APP/application.py`), two workspaces |
| Stage 5 – Email alerts (`APP/mailer.py`) | Implemented, sent automatically by the dashboard |
| Live IoT connectivity | **Not implemented** |

Runtime verification of each component is **Not yet documented**.

---

## 14. Limitations and Future Improvements

### Current limitations

- Streaming is simulated through dataset replay; there is no live sensor connectivity.
- Metro anomaly detection has low precision (36.3%).
- The IoT dataset has no ground-truth labels for evaluation.

### Potential future improvements

> The items below are development opportunities, **not** existing features.

- Live IoT sensor integration
- Production-grade real-time streaming
- Advanced predictive maintenance models
- Improved diagnostic explainability
- Enhanced RUL estimation
- Alert delivery tracking and escalation
- Additional industrial datasets
- Model monitoring and performance tracking
- Deployment and scalability improvements

---

## 15. Contributors

| Name | Role |
|---|---|
| *Not yet documented* | *Not yet documented* |

Supervisor: *Not yet documented*

---

## 16. License

License: **Not yet specified.** Add a `LICENSE` file and update the badge at the top of this document.
