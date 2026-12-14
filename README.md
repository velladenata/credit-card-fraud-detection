# Credit Card Fraud Detection

An end-to-end Machine Learning Operations (MLOps) project that detects fraudulent credit card transactions using a Random Forest Classifier.

This project covers the machine learning development workflow, including data preprocessing, feature engineering, imbalanced data handling, model training, API development, automated testing, Docker containerization, and Continuous Integration (CI).

## 1. Project Overview

Credit card fraud is a significant problem in the financial industry. Fraudulent transactions can cause financial losses for both customers and financial institutions.

This project aims to classify credit card transactions into two categories:

- **Not Fraud (0):** Legitimate transactions.
- **Fraud (1):** Fraudulent transactions.

The trained machine learning model is integrated with a FastAPI application, allowing users to submit transaction data and receive fraud predictions through a REST API.

The project also implements an MLOps workflow to support model deployment, automated testing, and application containerization.

## 2. Dataset

This project uses the Credit Card Fraud Detection dataset from Kaggle.

**Dataset:** [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

### Dataset Information

| Attribute | Description |
|---|---|
| Total transactions | 284,807 |
| Total features | 30 |
| Target variable | Class |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |

### Features

The dataset contains the following features:

- **Time:** Number of seconds elapsed between the first transaction and the transaction.
- **V1–V28:** Numerical features obtained through Principal Component Analysis (PCA) to protect sensitive transaction information.
- **Amount:** Transaction amount.
- **Class:** Target variable indicating whether a transaction is fraudulent (1) or legitimate (0).

### Imbalanced Data Handling

The original dataset has a highly imbalanced class distribution, where legitimate transactions significantly outnumber fraudulent transactions.

To address this issue, undersampling was applied to reduce the number of samples from the majority class (legitimate transactions). This process reduces the class imbalance and helps prevent the model from being overly influenced by the majority class. However, the resulting dataset remains somewhat imbalanced after undersampling. 

## 3. Machine Learning Development

The machine learning development process is documented in the `notebooks/` directory.

The notebooks contain the data exploration, preprocessing, feature engineering, model development, and evaluation workflow.

### Feature Engineering

The preprocessing pipeline generates three additional features:

| Feature | Description |
|---|---|
| Amount_log | Logarithmic transformation of the transaction amount using `log1p`. |
| Hour_sin | Sine transformation of transaction time to represent cyclical time information. |
| Hour_cos | Cosine transformation of transaction time to represent cyclical time information. |

These engineered features are combined with the original 30 transaction features, resulting in 33 input features.

### Imbalanced Data Handling

Undersampling is used during data preparation to reduce the number of legitimate transaction samples.

Although this technique reduces the imbalance, the resulting dataset is not completely balanced. The remaining class distribution is considered during model training and evaluation.

### Model

The project uses a **Random Forest Classifier** for binary classification.

The trained model is serialized using Joblib and stored at:

`models/fraud_detection_model.joblib`

The model expects 33 input features, consisting of the original 30 transaction features and three engineered features.

The saved model artifact is included in the repository because it is required by the FastAPI application for inference and by Docker during image building.

### Model Evaluation

Model performance is evaluated using classification metrics suitable for imbalanced classification problems:

- **Accuracy:** Measures the overall proportion of correctly classified transactions.
- **Precision:** Measures how many transactions predicted as fraud are actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions are successfully detected.
- **F1-score:** Represents the harmonic mean of precision and recall.
- **Confusion Matrix:** Provides a detailed view of correct and incorrect predictions for each class.

Precision and recall are particularly important because fraud detection requires identifying fraudulent transactions while minimizing false alarms.

## 4. Project Structure

```text
credit-card-fraud-detection/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   ├── main.py
│   └── preprocessing.py
│
├── models/
│   └── fraud_detection_model.joblib
│
├── notebooks/
│   ├── preprocessing.ipynb
│   └── model_training.ipynb
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_api.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── README.md
```

## 5. API Development

The project uses FastAPI to expose the trained machine learning model through REST API endpoints.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks whether the API is running. |
| POST | `/predict` | Predicts whether a transaction is fraudulent. |

### Health Check

Endpoint:

`GET /health`

Example response:

```json
{
  "status": "ok"
}
```

### Fraud Prediction

Endpoint:

`POST /predict`

The endpoint accepts a JSON request containing 30 transaction features:

- `Time`
- `V1` through `V28`
- `Amount`

The application then performs preprocessing, generates the additional features, and passes the resulting 33 features to the trained model.

Example response:

```json
{
  "prediction": 1,
  "label": "Fraud",
  "fraud_probability": 0.8189
}
```

The prediction and probability values above are illustrative.

## 6. Installation and Local Execution

### Prerequisites

- Python 3.11
- pip
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/velladenata/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the FastAPI Application

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

## 7. Automated Testing

Automated testing is implemented using Pytest to verify the correctness of preprocessing functions and API endpoints.

### Run Tests

```bash
python -m pytest -v
```

### Test Coverage

**Preprocessing Tests (`test_preprocessing.py`)**

- Output shape validation.
- Feature column validation.
- Logarithmic feature transformation.
- Negative transaction amount validation.
- Negative transaction time validation.
- Missing feature validation.
- Non-numeric input validation.
- Infinite value validation.
- DataFrame input validation.

**API Tests (`test_api.py`)**

- Health endpoint response validation.
- Prediction endpoint response validation.
- Missing transaction feature validation.

These tests help ensure that preprocessing and API functionality behave as expected.

## 8. Docker Deployment

Docker is used to containerize the FastAPI application and its dependencies, ensuring a consistent runtime environment.

### Prerequisites

- Docker Desktop

### Build and Run the Application

```bash
docker compose up --build -d
```

### Check Running Containers

```bash
docker ps
```

### Access the API

Once the container is running:

- API: `http://localhost:8000`
- Swagger documentation: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### Stop the Application

```bash
docker compose down
```

## 9. Continuous Integration (CI)

GitHub Actions is used to automate the Continuous Integration process.

The workflow configuration is stored in:

`.github/workflows/ci.yml`

### Workflow Triggers

The CI workflow is triggered by:

- Push events to the `main` branch.
- Pull requests targeting the `main` branch.
- Manual execution through `workflow_dispatch`.

### CI Pipeline Steps

1. **Checkout Repository:** Retrieves the project source code.
2. **Set Up Python:** Configures Python 3.11.
3. **Install Dependencies:** Installs the required Python packages.
4. **Verify Dependencies:** Checks dependency compatibility using `pip check`.
5. **Automated Testing:** Executes the test suite using Pytest.
6. **Validate Docker Compose:** Checks the Docker Compose configuration.
7. **Build Docker Image:** Builds the Docker image to verify that the application can be containerized successfully.

The CI pipeline helps identify errors early and ensures that code changes do not break the existing application or deployment configuration.

## 10. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning model and data processing |
| Joblib | Model serialization and loading |
| FastAPI | REST API development |
| Uvicorn | ASGI server |
| Pytest | Automated testing |
| Docker | Application containerization |
| Docker Compose | Container management |
| GitHub Actions | Continuous Integration |
| Jupyter Notebook | Model development and experimentation |

## 11. Project Scope

This project demonstrates an MLOps workflow covering data preprocessing, imbalanced data handling, machine learning model development, model inference, API development, automated testing, containerization, and Continuous Integration.

The application is deployed locally using Docker. GitHub Actions is configured to automate testing and Docker image building when changes are pushed to the repository or submitted through pull requests.

The trained model artifact and development notebooks are included in the repository to support reproducibility, model development documentation, and application deployment.

## 12. Frontend UI

A basic web interface is available in `frontend/`, built with HTML and vanilla JavaScript. It allows users to submit a transaction and view predictions from the FastAPI backend.

### Frontend Files

- `frontend/index.html`: Transaction input form and prediction result display.
- `frontend/script.js`: Input validation, API communication, and result handling.

### Features

- Accepts one transaction as JSON containing 30 raw features: `Time`, `V1`–`V28`, and `Amount`.
- Checks required features, finite numeric values, and non-negative `Time` and `Amount`.
- Sends validated transactions to `POST /predict`.
- Displays the prediction label and model fraud score as a percentage.
- Displays input, network, and HTTP error messages.

Feature engineering is performed by the backend. Users do not need to provide `Amount_log`, `Hour_sin`, or `Hour_cos`.

### Run the Frontend

First, start the backend using the Docker instructions in Section 8.

From the repository root, open a separate terminal and run:

```powershell
cd frontend
python -m http.server 5500 --bind 127.0.0.1
```

Keep this terminal running and open:

http://127.0.0.1:5500/index.html

The frontend sends prediction requests to:

http://127.0.0.1:8000/predict

The backend CORS configuration allows the frontend origin `http://127.0.0.1:5500`.

### Local Integration Verification

The integration was manually verified with a sample transaction:

- `GET /health` returned `{"status":"ok"}`.
- A prediction request from the browser returned HTTP `200`.
- The frontend displayed `Not Fraud` with a model fraud score of `1.87%`.

This result describes the tested sample transaction.

### 13. Access Jenkins Dashboard

After starting the Jenkins container, open the Jenkins dashboard through your web browser.

- Dashboard URL:

http://localhost:8080

- To check whether Jenkins is running:

docker ps --filter "name=jenkins"

- If the Jenkins container is stopped, start it using:

docker start jenkins

- To open the dashboard directly from PowerShell:

Start-Process "http://localhost:8080"

- First-time setup:

If this is the first time accessing Jenkins, retrieve the initial administrator password using:

docker exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword

Copy the password into the Jenkins setup page and complete the initial configuration.

Access the Deployed FastAPI Application

Once the Jenkins CD pipeline completes successfully, verify that the FastAPI application is running.

1. Check the Docker container:

docker ps --filter "name=fraud-detection-api"

2. Check the API health:

Invoke-RestMethod http://localhost:8000/health

Expected response:

{
  "status": "ok",
  "model": "Random Forest"
}

3. Open the FastAPI Swagger UI: