from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import FrontendFiles


def test_pages_are_revalidated_but_hashed_assets_are_not(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html>")
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)")
    app = FastAPI()
    app.mount("/", FrontendFiles(directory=tmp_path, html=True), name="frontend")
    client = TestClient(app)

    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/index.html").headers["cache-control"] == "no-cache"
    assert "cache-control" not in client.get("/assets/index-abc123.js").headers
