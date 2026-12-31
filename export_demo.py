"""Refresh the Vercel examples with the bundled inference service."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from inference.main import app


def export():
    with TestClient(app) as client:
        health = client.get("/health").raise_for_status().json()
        presets = client.get("/presets").raise_for_status().json()["presets"]
        if not health["ready"] or len(presets) != 6:
            raise RuntimeError("Incomplete production bundle or preset images")
        results = {}
        for item in presets:
            image = client.get(item["image_url"]).raise_for_status().content
            response = client.post("/predict", data={"text": item["caption"]},
                                   files={"image": (item["image_file"], image, "image/jpeg")})
            results[item["id"]] = response.raise_for_status().json()
        output = {"health": health, "presets": presets, "results": results}
        Path("frontend/demo.json").write_text(json.dumps(output, indent=2), encoding="utf8")


if __name__ == "__main__":
    export()
