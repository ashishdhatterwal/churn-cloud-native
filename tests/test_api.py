from fastapi.testclient import TestClient
from app.api import app
client = TestClient(app)
def test_health():
    assert client.get("/health").status_code == 200
def test_deployment():
    r = client.get("/deployment")
    assert r.status_code == 200
    assert r.json()["openapi"] == "/openapi.json"
def test_flow():
    assert client.get("/flow").json()["schedule_seconds"] == 120
def test_openapi():
    assert client.get("/openapi.json").status_code == 200
def test_validation():
    assert client.post("/predict", json={"tenure": -5}).status_code == 422
