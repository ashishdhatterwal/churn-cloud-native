# Customer Churn | API-driven Cloud Native Solutions Assignment I

A runnable data science/DataOps solution with public dataset ingestion, preprocessing, EDA, model training, monitoring, REST API and cloud-ready deployment.

## Dataset
IBM's public Telco Customer Churn CSV (7,043 customer records):
https://github.com/IBM/watsonx-ai-samples/blob/master/cpd4.5/data/customer_churn/WA_FnUseC_TelcoCustomerChurn.csv
The first worker run downloads the CSV. Internet is required once; later runs reuse the local copy. No fabricated data is used.

## Quick start: Docker (recommended)
```bash
docker compose up --build -d
docker compose logs -f worker
```
Open:
- Dashboard: http://localhost:8501
- API docs / Swagger: http://localhost:8000/docs
- OpenAPI specification: http://localhost:8000/openapi.json
- Health: http://localhost:8000/health
- Pipeline history: http://localhost:8000/pipeline/runs

The worker starts immediately, then schedules subsequent runs at **120-second start-to-start intervals**, except when a run takes longer than 120 seconds. It never overlaps runs. The dashboard displays SQLite-backed execution history shared via a Docker volume. Initial training may take longer than two minutes.

## Quick start: without Docker
```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.once
```
In three separate terminals (with the virtual environment active):
```bash
python -m app.worker
uvicorn app.api:app --reload
streamlit run app/dashboard.py
```
Set `API_URL=http://localhost:8000` for the local Streamlit process if necessary. Artifacts default to `./artifacts`.

## Four built-in/application API details
1. `GET /openapi.json`: built-in FastAPI OpenAPI contract.
2. `GET /deployment`: application version, runtime and deployment details.
3. `GET /flow`: pipeline stages and schedule.
4. `GET /pipeline/status`: latest scheduled run status and timestamps.
Additional: `GET /health`, `GET /model/metrics`, `GET /pipeline/runs`, `GET /eda/report`, `POST /predict`.

## Example API requests
```bash
curl -i http://localhost:8000/health
curl -i http://localhost:8000/deployment
curl -i http://localhost:8000/flow
curl -i http://localhost:8000/pipeline/status
curl -i http://localhost:8000/model/metrics
curl -i http://localhost:8000/openapi.json
curl -i -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"tenure":12,"MonthlyCharges":70.5,"TotalCharges":846,"Contract":"Month-to-month","InternetService":"Fiber optic","PaymentMethod":"Electronic check"}'
```
Expected status: 200 for ready endpoints; 503 before training for model-dependent endpoints; 422 for invalid input. Prediction values depend on actual trained model and must be captured after execution.

## Tests
```bash
pytest -q
```

## Azure VM deployment option
1. Provision an Ubuntu VM with Docker Engine and Docker Compose plugin, sufficient CPU/RAM, and outbound HTTPS access to GitHub for the initial dataset download.
2. Copy/extract this project on the VM and run `docker compose up --build -d`.
3. Prefer SSH tunnels for a classroom demo: `ssh -L 8501:localhost:8501 -L 8000:localhost:8000 user@vm-public-ip`. Avoid exposing ports 8000/8501 publicly without HTTPS, authentication, and network controls.
4. Open localhost:8501 and localhost:8000/docs on your laptop. Capture dashboard, logs, Swagger/Postman, and deployment evidence.
5. For repeatable demo, keep the worker running for 2-3 cycles and capture successive run IDs/timestamps.

## Assignment mapping
- 1.1: Churn business problem (retention prioritization).
- 1.2: IBM public dataset, validated row count and columns.
- 1.3: `app/pipeline.py` missing values, median numeric imputation, types, summary statistics, standardization.
- 1.4: numeric correlation, categorical churn rate, tenure binning, one-hot encoding, permutation feature importance, univariate/bivariate plots.
- 1.5: `app/worker.py` automatic 120-second runs; SQLite log, cloud dashboard. This is application-level scheduling, not GitHub Actions scheduling.
- 3.1-3.3: FastAPI built-in OpenAPI, application endpoints, Swagger/Postman request and status-code evidence.

## Report/video evidence checklist
- Source dataset and record count; preprocessing stats; missing values; charts; feature importance; model metrics.
- `docker compose ps`, `docker compose logs worker`, dashboard run history with two different timestamps.
- API docs, four successful GET calls, prediction POST and validation 422.
- Cloud VM or cloud dashboard screenshot (only after actual deployment).
- Group member contribution table with actual names and responsibilities, plus 5-8 minute demo video.

## Design notes / limitations
- Dataset is a teaching dataset; metrics are from a stratified held-out split, not a production validation study.
- Train-only fitted imputation, scaling and encoding prevent test leakage. Original `customerID` is excluded.
- Local joblib artifacts are trusted only; do not load untrusted model files.
- Training every two minutes is intentionally inefficient and solely to demonstrate assignment automation.
- No authentication or TLS is included. Use restricted network access for demos.
- Worker should have a single replica. Shared SQLite is suitable for a small classroom demonstration, not distributed production deployment.
- Report screenshots, actual run metrics, video, cloud deployment and group contribution details must be produced from real execution.
