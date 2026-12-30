import json
from pathlib import Path

from fastapi.testclient import TestClient
from inference.main import app


def test_demo_integrity():
    data = json.loads(Path("frontend/demo.json").read_text("utf8"))
    assert len(data["presets"]) == 5
    for preset in data["presets"]:
        assert (Path("data/images") / preset["image_file"]).is_file()
        result = data["results"][preset["id"]]
        assert result["checkpoint_sha256"] == data["health"]["checkpoint_sha256"]
        assert result["status"] == "success"


def test_validation_limits():
    client = TestClient(app)
    assert client.post("/predict", data={"threshold": "1.5"}).status_code == 422
    assert client.post("/predict/text-only", json={"text": "x" * 4097}).status_code == 422
    assert client.post("/predict", data={"text": "x" * 4097}).status_code == 422
