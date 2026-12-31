import json
from pathlib import Path

from fastapi.testclient import TestClient
from inference.main import app


def test_demo_integrity():
    data = json.loads(Path("frontend/demo.json").read_text("utf8"))
    assert len(data["presets"]) == 6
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

def test_live_earthquake_examples():
    client = TestClient(app)
    presets = {p["id"]: p for p in client.get("/presets").json()["presets"]}
    recorded = json.loads(Path("frontend/demo.json").read_text("utf8"))
    for name in ("preset_visible_damage", "preset_earthquake_match", "preset_sports_mismatch"):
        p = presets[name]
        image = client.get(p["image_url"]).raise_for_status().content
        result = client.post("/predict", data={"text": p["caption"]},
                             files={"image": (p["image_file"], image, "image/jpeg")}).raise_for_status().json()
        expected = recorded["results"][name]
        assert result["checkpoint_sha256"] == expected["checkpoint_sha256"]
        assert abs(result["calibrated_mismatch_probability"] - expected["calibrated_mismatch_probability"]) < 0.005
        assert result["verdict"] == expected["verdict"]
