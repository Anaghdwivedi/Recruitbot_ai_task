"""Automated tests for the FastAPI Web Studio backend endpoints."""

from fastapi.testclient import TestClient

from src.web.api import create_app


def test_web_studio_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "Architectural Vision Studio" in res_root.text

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    h = res_health.json()
    assert h["status"] == "ok"
    assert h["onnx_ready"] is True

    res_proj = client.get("/api/projects")
    assert res_proj.status_code == 200
    projs = res_proj.json()
    names = {p["name"] for p in projs}
    assert "FloorPlan1" in names
    assert "FloorPlan2" in names

    for pname in ("FloorPlan1", "FloorPlan2"):
        detail = client.get(f"/api/projects/{pname}")
        assert detail.status_code == 200
        payload = detail.json()
        assert len(payload["walls"]) >= 20
        assert len(payload["grids"]) >= 12
        assert len(payload["openings"]) >= 25

        xlsx = client.get(f"/api/projects/{pname}/files/{pname}_Complete_Report.xlsx")
        assert xlsx.status_code == 200
        assert len(xlsx.content) > 4000
