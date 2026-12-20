from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from embroidery_renderer import api  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo.pes"


@pytest.fixture()
def client() -> TestClient:
    return TestClient(api.app)


def test_info_and_health(client: TestClient) -> None:
    info = client.get("/").json()
    assert ".pes" in info["formats"] and info["limits"]["max_width"] > 0
    assert client.get("/health").json() == {"status": "ok"}


def test_render_returns_png(client: TestClient) -> None:
    with DEMO.open("rb") as fh:
        res = client.post(
            "/render", files={"file": ("demo.pes", fh)}, data={"width": "300", "supersample": "1"}
        )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    image = Image.open(io.BytesIO(res.content))
    assert image.width == 300 and image.mode == "RGBA"


def test_render_rejects_bad_input(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = client.post("/render", files={"file": ("notes.txt", b"hello")})
    assert bad.status_code == 415
    broken = client.post("/render", files={"file": ("broken.pes", b"#PES0001 not really")})
    assert broken.status_code == 422
    wide = client.post(
        "/render", files={"file": ("demo.pes", DEMO.read_bytes())}, data={"width": "99999"}
    )
    assert wide.status_code == 422
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    big = client.post("/render", files={"file": ("demo.pes", DEMO.read_bytes())})
    assert big.status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(api, "MAX_STITCHES", 5)
    many = client.post(
        "/render", files={"file": ("demo.pes", DEMO.read_bytes())}, data={"width": "200"}
    )
    assert many.status_code == 413


def test_render_size_limits(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def post(width: int) -> Any:
        return client.post(
            "/render",
            files={"file": ("demo.pes", DEMO.read_bytes())},
            data={"width": str(width), "supersample": "1"},
        )

    monkeypatch.setattr(api, "MAX_SAMPLES", 40_000)
    res = post(800)
    assert res.status_code == 422
    # El ancho que sugiere el mensaje cabe de verdad.
    fits = int(re.findall(r"width (\d+)", res.json()["detail"])[0])
    assert 16 <= fits < 800 and post(fits).status_code == 200
    monkeypatch.setattr(api, "MAX_RESPONSE_BYTES", 100)
    assert post(fits).status_code == 413


def test_render_accepts_any_file_name(client: TestClient) -> None:
    res = client.post(
        "/render",
        files={"file": ("ñandú 刺繍.pes", DEMO.read_bytes())},
        data={"width": "100", "supersample": "1"},
    )
    assert res.status_code == 200
    assert "%C3%B1" in res.headers["content-disposition"]
