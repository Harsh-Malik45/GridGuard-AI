# ⚡ GridGuard AI

### Intelligent Electricity Risk Screening using Explainable Machine Learning

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![LightGBM](https://img.shields.io/badge/LightGBM-Machine%20Learning-green)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-orange)
![Deployment](https://img.shields.io/badge/Deployment-Live-brightgreen)
![Version](https://img.shields.io/badge/Version-1.0.0-blue)

GridGuard AI is an end-to-end machine learning platform designed to analyze electricity consumption patterns, identify potentially suspicious consumer behavior, and support risk-based inspection prioritization.

The platform combines historical electricity consumption analysis, advanced feature engineering, imbalanced classification, probability calibration, decision threshold optimization, and SHAP-based explainability within an interactive web application.

Rather than treating machine learning predictions as definitive evidence of electricity theft, GridGuard AI provides calibrated risk estimates and interpretable insights to support informed human decision-making.

---

## 🌐 Live Application

**Live Demo:** [Launch GridGuard AI](https://gridguard-ai-ml.streamlit.app)

The application is deployed using Streamlit Community Cloud for the frontend and Render for the containerized FastAPI backend.

> The application uses free cloud hosting. Initial requests after periods of inactivity may experience cold-start delays.

---

## 📌 Table of Contents

- Project Overview
- Problem Statement
- Project Objectives
- Key Features
- System Architecture
- Technology Stack
- Dataset Overview
- Machine Learning Pipeline
- Model Performance
- Explainable AI
- Application Modules
- Project Structure
- Installation and Setup
- Docker Deployment
- API Documentation
- Testing and Validation
- Cloud Deployment
- Limitations
- Future Enhancements
- Dataset Attribution
- Disclaimer

---

## 📖 Project Overview

Electricity theft and irregular consumption patterns contribute to non-technical losses in power distribution systems. Traditional inspection methods can be expensive, time-consuming, and difficult to scale across large consumer populations.

GridGuard AI addresses this challenge through a machine learning-based risk screening approach that analyzes historical electricity consumption records and identifies consumers who may require further investigation.

The system provides:

- Individual consumer risk prediction.
- Large-scale consumer screening through CSV uploads.
- Calibrated risk probabilities.
- Inspection prioritization.
- Transparent model explanations.
- Interactive analytical dashboards.
- Production-oriented API integration.

---

## 🎯 Problem Statement

Manual inspection of electricity consumers is resource-intensive, particularly when suspicious consumption behavior is difficult to distinguish from normal variations.

The underlying machine learning problem presents several challenges:

- Highly imbalanced classification data.
- Missing electricity consumption readings.
- Complex temporal consumption patterns.
- Seasonal and behavioral variations.
- False positives and false negatives.
- Limited interpretability of machine learning predictions.
- Efficient prioritization of inspection resources.

GridGuard AI aims to address these challenges using a structured, explainable, and reproducible machine learning workflow.

---

## 🚀 Project Objectives

- Analyze historical electricity consumption behavior.
- Identify meaningful statistical and temporal patterns.
- Handle missing readings without introducing data leakage.
- Address class imbalance during model training.
- Compare multiple machine learning algorithms.
- Optimize classification performance.
- Generate calibrated risk probabilities.
- Improve inspection prioritization through threshold optimization.
- Explain individual and global model behavior.
- Develop a reusable production inference pipeline.
- Expose machine learning functionality through REST APIs.
- Build and deploy an interactive cloud-hosted application.

---

## ✨ Key Features

### Intelligent Risk Prediction

- LightGBM-based binary classification.
- Calibrated electricity theft risk probabilities.
- Optimized decision threshold.
- Individual consumer screening.
- Inspection-oriented prediction statuses.

### Bulk Consumer Screening

- CSV-based batch prediction.
- Support for up to 1,000 consumers per API request.
- Risk-based consumer prioritization.
- Search, filtering, and sorting.
- Downloadable prediction results.

### Advanced Data Processing

- Hybrid missing-value imputation.
- Missing-data pattern analysis.
- Statistical and temporal feature extraction.
- Consumption anomaly indicators.
- Input schema validation.
- Insufficient-data detection.

### Explainable Artificial Intelligence

- SHAP-based global feature importance.
- Individual prediction explanations.
- Feature contribution analysis.
- SHAP waterfall visualizations.
- Positive and negative model score contributions.

### Interactive Analytics

- Electricity consumption visualizations.
- Data quality analysis.
- Classification performance metrics.
- Confusion matrix analysis.
- Calibration performance.
- Inspection effectiveness analysis.
- Production inference benchmarks.

### Production-Oriented Architecture

- Modular FastAPI backend.
- Reusable inference pipeline.
- Cached model loading.
- Request validation.
- Concurrent inference limits.
- Docker containerization.
- Cloud deployment.

---

## 🏗️ System Architecture

```text
                    USER / WEB BROWSER
                            |
                            v
                STREAMLIT COMMUNITY CLOUD
                -------------------------
                Interactive Dashboard
                CSV Upload and Validation
                Data Visualization
                Prediction Results
                            |
                       HTTPS / REST
                            |
                            v
                      RENDER CLOUD
                -------------------------
                     FastAPI Backend
                            |
                  Request Validation
                            |
                            v
                Production Inference Pipeline
                            |
                  Missing Data Imputation
                            |
                    Feature Engineering
                            |
                   Feature Preprocessing
                            |
                     LightGBM Model
                            |
                  Probability Calibration
                            |
                  Decision Thresholding
                            |
              +-------------+-------------+
              |                           |
       Risk Prediction              SHAP Explanation
              |                           |
              +-------------+-------------+
                            |
                      JSON Response
                            |
                    Streamlit Dashboard
```

The frontend and backend are independently deployed, allowing the user interface and machine learning inference components to be maintained separately.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas, SciPy |
| Machine Learning | Scikit-learn, LightGBM, XGBoost |
| Imbalanced Learning | Imbalanced-learn, SMOTE |
| Explainable AI | SHAP |
| Model Serialization | Joblib |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| Data Validation | Pydantic |
| Frontend Framework | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| API Communication | Requests, HTTPX |
| Development Environment | Jupyter Notebook, VS Code |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| Version Control | Git, GitHub |
| Backend Hosting | Render |
| Frontend Hosting | Streamlit Community Cloud |

---

## 📊 Dataset Overview

The project uses historical daily electricity consumption records containing consumer-level consumption measurements and binary electricity theft labels.

| Dataset Property | Value |
|---|---:|
| Total Consumers | 42,372 |
| Daily Consumption Features | 1,034 |
| Observation Start Date | January 1, 2014 |
| Observation End Date | October 31, 2016 |
| Training Consumers | 33,897 |
| Held-out Test Consumers | 8,475 |
| Classification Type | Binary Classification |

### Target Classes

| Label | Description |
|---|---|
| 0 | Normal consumer label |
| 1 | Electricity theft consumer label |

The dataset contains missing readings, imbalanced target classes, and complex consumption patterns, making it suitable for evaluating practical electricity risk screening techniques.

Raw and processed consumer datasets are excluded from the GitHub repository. Synthetic demonstration files are provided for application testing.

---

## 🧠 Machine Learning Pipeline

```text
Historical Electricity Consumption Data
                  |
                  v
        Exploratory Data Analysis
                  |
                  v
        Training / Test Separation
                  |
                  v
         Missing Data Processing
                  |
                  v
          Feature Engineering
                  |
                  v
         Feature Preprocessing
                  |
                  v
          Imbalance Handling
                  |
                  v
           Model Comparison
                  |
                  v
        Hyperparameter Optimization
                  |
                  v
         Probability Calibration
                  |
                  v
       Decision Threshold Optimization
                  |
                  v
        Held-out Test Evaluation
                  |
                  v
           SHAP Explainability
                  |
                  v
       Production Inference Pipeline
                  |
                  v
          FastAPI and Streamlit
```

### 1. Exploratory Data Analysis

- Target class distribution.
- Missing-value analysis.
- Electricity consumption distributions.
- Temporal consumption behavior.
- Seasonal variations.
- Consumption anomalies.

### 2. Data Preprocessing

- Consumer-level training and test separation.
- Hybrid consumption imputation.
- Missing-data indicator generation.
- Input consistency validation.
- Fold-specific preprocessing during model development.
- Data leakage prevention.

### 3. Feature Engineering

The system generates 123 engineered features from historical electricity consumption records.

After final feature preprocessing, the model operates on 140 processed features.

Feature categories include:

- Statistical consumption features.
- Distribution-based features.
- Temporal consumption features.
- Weekly and monthly consumption patterns.
- Seasonal consumption behavior.
- Rolling-window statistics.
- Consumption variability.
- Trend and autocorrelation features.
- Zero-consumption patterns.
- Missing-data indicators.
- Anomaly-related features.

### 4. Model Training and Comparison

Multiple machine learning approaches were evaluated during model development, including:

- LightGBM.
- XGBoost.
- HistGradientBoosting.

The final production model uses LightGBM.

### 5. Class Imbalance Handling

Electricity theft detection involves a significantly imbalanced target distribution.

The project evaluates imbalance-handling strategies and uses SMOTE within the selected production training configuration.

Resampling is restricted to training data to prevent contamination of validation and test datasets.

### 6. Probability Calibration

Sigmoid calibration is applied to improve the reliability of predicted risk probabilities.

This enables the application to provide risk estimates that are better aligned with observed outcomes.

### 7. Decision Threshold Optimization

Instead of relying on the conventional classification threshold of 0.50, GridGuard AI uses an optimized threshold designed for inspection-oriented risk screening.

**Frozen production threshold: 0.117451583376**

The threshold prioritizes identifying more potentially suspicious consumers while accepting a higher false-positive rate.

The held-out test dataset was not used to select the production threshold.

---

## 📈 Final Model Performance

The final production model was evaluated on an independent held-out test dataset containing 8,475 consumers.

### Classification Metrics

| Metric | Result |
|---|---:|
| Accuracy | 82.74% |
| Balanced Accuracy | 72.69% |
| Precision | 27.10% |
| Recall | 60.58% |
| Specificity | 84.80% |
| F1 Score | 37.45% |
| F2 Score | 48.58% |
| ROC-AUC | 0.8238 |
| Average Precision | 0.4231 |
| Matthews Correlation Coefficient | 0.3227 |
| Brier Score | 0.0622 |
| Log Loss | 0.2248 |

### Confusion Matrix

| Actual / Predicted | Not Flagged | Flagged |
|---|---:|---:|
| Normal Label | 6,574 | 1,178 |
| Theft Label | 285 | 438 |

### Performance Interpretation

Accuracy alone is not an appropriate measure of success for highly imbalanced electricity theft detection.

The final model emphasizes recall, ranking quality, calibrated probabilities, and inspection effectiveness.

The model identified 438 out of 723 theft-labelled consumers in the held-out test dataset.

However, it also flagged 1,178 normal-labelled consumers, demonstrating why predictions must be interpreted as inspection recommendations rather than definitive conclusions.

---

## 🎯 Inspection Effectiveness

GridGuard AI supports risk-based inspection prioritization by identifying consumers with elevated estimated risk.

| Operational Metric | Result |
|---|---:|
| Total Test Consumers | 8,475 |
| Theft-labelled Consumers | 723 |
| Consumers Flagged | 1,616 |
| Inspection Rate | 19.07% |
| Theft-labelled Consumers Identified | 438 |
| Expected Positive Labels from Random Inspection | 137.86 |
| Inspection Lift over Random Selection | 3.18× |
| Average Precision Lift over Random Baseline | 4.96× |

At the selected decision threshold, the model identifies approximately 3.18 times as many theft-labelled consumers as random inspection would be expected to identify using the same inspection budget.

These results are based on historical held-out evaluation and do not represent independently verified real-world inspection outcomes.

---

## 📉 Probability Calibration Results

| Metric | Before Calibration | After Calibration |
|---|---:|---:|
| Brier Score | 0.0636 | 0.0622 |
| Log Loss | 0.2287 | 0.2248 |
| Expected Calibration Error | 0.022656 | 0.009601 |

Calibration reduced Expected Calibration Error by approximately 57.62%, improving the alignment between predicted probabilities and observed outcomes on the held-out dataset.

---

## 🔍 Explainable AI

GridGuard AI integrates SHAP (SHapley Additive exPlanations) to improve model transparency.

### Global Explainability

Global SHAP analysis identifies the features that contribute most strongly to overall model behavior.

Important features include:

- Longest Missing Gap.
- Zero Consumption Count.
- Minimum Consumption.
- Spring Consumption Variability.
- Longest Observed Zero Run.
- Missing Reading Count.
- Available Reading Count.

### Local Explainability

Individual consumer predictions can be analyzed through:

- Feature-level SHAP contributions.
- Positive and negative score contributions.
- Local feature importance.
- SHAP waterfall charts.
- Base value and reconstructed model score.
- Additivity verification.

SHAP explanations operate in the raw model score space rather than the calibrated probability space.

Feature contributions explain model behavior and should not be interpreted as causal evidence of electricity theft.

---

## 💻 Application Modules

| Module | Functionality |
|---|---|
| Home | Platform overview and navigation |
| Single Prediction | Individual consumer risk screening |
| Bulk Prediction | CSV-based batch consumer screening |
| Explainable AI | Individual SHAP explanations |
| Model Performance | Classification and calibration analytics |
| Feature Importance | Global model explainability |
| System Health | API connectivity and production benchmarks |
| About | Project information and responsible AI guidelines |

### Prediction Statuses

| Status | Meaning |
|---|---|
| Flagged for Inspection | Estimated risk meets or exceeds the production threshold |
| Not Flagged | Estimated risk is below the production threshold |
| Insufficient Data | Available readings do not meet the minimum requirement |

The production inference pipeline requires at least 30 observed consumption readings before generating a risk prediction.

---

## 📂 Project Structure

```text
GridGuard-AI/
|
├── .streamlit/
│   └── config.toml
|
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── routes/
│   ├── services/
│   ├── tests/
│   ├── requirements.txt
│   └── Dockerfile
|
├── frontend/
│   ├── .streamlit/
│   ├── assets/
│   ├── components/
│   ├── views/
│   ├── utils/
│   ├── sample_data/
│   ├── app.py
│   ├── config.py
│   ├── api_client.py
│   ├── requirements.txt
│   └── Dockerfile
|
├── notebooks/
│   └── Machine learning development notebooks
|
├── src/
│   ├── feature_engineering.py
│   ├── fold_preprocessing.py
│   ├── phase6_modeling.py
│   └── inference/
│       ├── config.py
│       ├── model_loader.py
│       ├── validation.py
│       ├── pipeline.py
│       └── explainer.py
|
├── models/
│   └── phase6/
│       └── full/
│           └── f1c0a0465ba049febd4f/
│               ├── inference.joblib
│               └── metadata.json
|
├── reports/
│   ├── phase7/
│   ├── phase8/
│   ├── phase9/
│   └── Additional experiment and testing reports
|
├── .dockerignore
├── .gitignore
├── .env.example
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.14
- Git
- Docker Desktop (optional)
- Access to the project repository

### 1. Clone the Repository

```bash
git clone https://github.com/Harsh-Malik45/GridGuard-AI.git
cd GridGuard-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

For machine learning development and experimentation:

```bash
pip install -r requirements-dev.txt
```

### 4. Start the FastAPI Backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload
```

Backend URL:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

### 5. Start the Streamlit Frontend

Open a separate terminal, activate the virtual environment, and run:

```bash
python -m streamlit run frontend/app.py
```

Frontend URL:

```text
http://localhost:8501
```

---

## 🐳 Docker Deployment

GridGuard AI provides separate Docker images for the backend and frontend, managed through Docker Compose.

### Build and Start Containers

```bash
docker compose up -d --build
```

### Check Container Status

```bash
docker compose ps
```

### View Application Logs

```bash
docker compose logs -f
```

### Monitor Resource Usage

```bash
docker stats
```

### Stop the Application

```bash
docker compose down
```

### Local Docker Services

| Service | URL |
|---|---|
| Frontend | http://localhost:8501 |
| Backend | http://localhost:8000 |
| Swagger Documentation | http://localhost:8000/docs |

Docker Compose manages service networking, environment configuration, container health checks, and backend startup dependencies.

---

## 🔐 Environment Configuration

The repository includes an `.env.example` file containing example Docker configuration values.

| Variable | Description |
|---|---|
| BACKEND_PORT | Backend host port |
| FRONTEND_PORT | Frontend host port |
| API_BASE_URL | Backend API URL |
| OMP_NUM_THREADS | OpenMP thread limit |
| OPENBLAS_NUM_THREADS | OpenBLAS thread limit |
| MKL_NUM_THREADS | MKL thread limit |

Example Docker configuration:

```env
BACKEND_PORT=8000
FRONTEND_PORT=8501
API_BASE_URL=http://backend:8000
OMP_NUM_THREADS=2
OPENBLAS_NUM_THREADS=2
MKL_NUM_THREADS=2
```

Private environment files should not be committed to version control.

---

## 📡 API Documentation

The FastAPI backend exposes REST endpoints for prediction, explainability, model information, and system monitoring.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Backend health status |
| GET | `/model-info` | Production model information |
| GET | `/schema` | Required input schema |
| GET | `/model-performance` | Held-out evaluation metrics |
| GET | `/feature-importance` | Global SHAP importance |
| GET | `/benchmarks` | Production inference benchmarks |
| POST | `/predict` | Single consumer prediction |
| POST | `/predict-bulk` | Bulk CSV prediction |
| POST | `/explain` | Individual SHAP explanation |

### Health Check Example

```bash
curl http://localhost:8000/health
```

Example response:

```json
{
  "status": "healthy",
  "service": "GridGuard AI",
  "version": "1.0.0",
  "model_loaded": true
}
```

### Single Prediction Input

The prediction endpoint accepts:

- A unique consumer identifier.
- A dictionary containing all 1,034 required consumption dates.
- Numeric consumption readings or null values for missing readings.

The `/schema` endpoint provides the complete list of required dates.

### Prediction Output

The API returns:

- Consumer identifier.
- Calibrated risk probability.
- Binary prediction.
- Production decision threshold.
- Inspection status.
- Available reading count.
- Missing reading count.
- Missing percentage.
- Responsible-use disclaimer.

### Bulk Prediction

The bulk prediction endpoint accepts a CSV file containing a consumer identifier and all required daily consumption columns.

Production API limits:

| Constraint | Limit |
|---|---:|
| Consumers per Bulk Request | 1,000 |
| Maximum CSV Upload Size | 20 MB |
| Required Date Columns | 1,034 |
| Minimum Observed Readings | 30 |
| Maximum SHAP Features Requested | 30 |

---

## 🧪 Testing and Validation

The project includes automated backend testing and manual end-to-end application validation.

### Automated Backend Tests

The backend test suite covers:

- API endpoint functionality.
- Model loading.
- Prediction reproducibility.
- Input schema validation.
- Missing and insufficient readings.
- Invalid and negative consumption values.
- Duplicate consumer identifiers.
- Bulk prediction limits.
- SHAP explanation generation.
- Single and bulk prediction consistency.
- Concurrent inference limits.
- Error handling.

The backend test suite recorded 38 passing tests during development.

Run the tests:

```bash
python -m pytest backend/tests -v
```

### Production Inference Verification

The production inference pipeline was validated against held-out evaluation predictions.

For the 8,472 eligible test consumers, production risk probabilities and classification results matched the corresponding evaluation outputs to numerical precision.

Three consumers with insufficient observed readings were excluded from production prediction.

### End-to-End Testing

Application testing includes:

- Local frontend and backend integration.
- Docker container startup and health checks.
- Single and bulk prediction workflows.
- SHAP explanation visualizations.
- Data validation and abstention behavior.
- Prediction result exports.
- Cloud frontend and backend connectivity.

---

## ⚡ Production Inference Benchmarks

Local production inference benchmarks were recorded during development.

| Workload | Mean / Recorded Execution Time |
|---|---:|
| Single Consumer Prediction | 1.31 seconds |
| Individual SHAP Explanation | 1.73 seconds |
| Bulk Prediction — 100 Consumers | 1.76 seconds |
| Bulk Prediction — 500 Consumers | 2.34 seconds |
| Bulk Prediction — 1,000 Consumers | 3.34 seconds |

These measurements were obtained in the local development environment using the production inference pipeline.

Actual cloud performance depends on available resources, network latency, concurrent requests, and cold-start behavior.

---

## ☁️ Cloud Deployment

| Component | Deployment Platform |
|---|---|
| Frontend | Streamlit Community Cloud |
| Backend | Render |
| ML Inference | Containerized FastAPI Backend |
| Model Storage | Serialized Production Model |
| Version Control | GitHub |
| Communication | HTTPS REST API |

### Backend Deployment

The FastAPI backend is deployed on Render using a dedicated Dockerfile.

The deployment includes:

- Frozen production model.
- Feature engineering pipeline.
- Probability calibration.
- SHAP explanation engine.
- Required evaluation reports.
- API health monitoring.

### Frontend Deployment

The Streamlit frontend is deployed on Streamlit Community Cloud and communicates with the backend through a configurable API base URL.

The frontend does not need to load the trained machine learning model directly.

---

## ⚠️ Limitations

- Predictions indicate estimated risk rather than confirmed electricity theft.
- The model was developed using historical electricity consumption data.
- Generalization to different geographic regions and modern consumption patterns requires further validation.
- Missing-data patterns may reflect technical or operational issues unrelated to electricity theft.
- False positives and false negatives remain possible.
- The production model requires the expected historical consumption date schema.
- Cloud free-tier resources may limit concurrent and large-scale inference.
- Authentication and advanced API rate limiting are not implemented.
- The application is intended for demonstration and research rather than autonomous enforcement.

---

## 🔮 Future Enhancements

- Support for flexible consumption observation windows.
- Real-time smart meter data integration.
- Automated model retraining pipelines.
- Data drift and model performance monitoring.
- Authentication and role-based access control.
- Secure prediction history management.
- Asynchronous large-scale batch processing.
- Enhanced API rate limiting.
- Inspection feedback integration.
- Geographic risk analysis.
- Improved mobile dashboard responsiveness.
- Independent validation using contemporary electricity consumption datasets.

---

## 📚 Dataset Attribution and Acknowledgements

This project uses historical electricity consumption data for electricity theft detection research and educational machine learning experimentation.

The original dataset creators and research contributors retain their respective rights and should be credited according to the dataset's original distribution and licensing terms.

The project also acknowledges the open-source communities behind:

- Scikit-learn
- LightGBM
- XGBoost
- Imbalanced-learn
- SHAP
- FastAPI
- Streamlit
- Plotly
- Docker

---

## ⚖️ Responsible AI Disclaimer

GridGuard AI is an educational and research-oriented machine learning risk screening platform.

Its predictions, probabilities, and SHAP explanations must not be treated as proof of electricity theft.

Any real-world investigation or inspection decision requires independent verification, appropriate authorization, domain expertise, and human oversight.

Users should avoid uploading confidential or personally identifiable consumer information to the public demonstration.

---

## 👨‍💻 Author

**Harsh Malik**

Machine Learning | Artificial Intelligence | Python | End-to-End ML Development

GitHub: [Harsh-Malik45](https://github.com/Harsh-Malik45)

---

### GridGuard AI — From Historical Consumption Data to Explainable Risk Intelligence

*Built with Python, Machine Learning, Explainable AI, FastAPI, Streamlit, Docker, and Cloud Deployment.*
