from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.test_api import upload

ROI = {
    "name": "tumour",
    "kind": "rectangle",
    "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [600, 0], [600, 400], [0, 400], [0, 0]]]},
}


def make_roi(client: TestClient, tiff_file: Path) -> tuple[str, str]:
    slide = upload(client, tiff_file).json()
    roi = client.post(f"/api/slides/{slide['id']}/rois", json=ROI).json()
    return slide["id"], roi["id"]


def test_create_list_and_get(client: TestClient, tiff_file: Path) -> None:
    slide_id, roi_id = make_roi(client, tiff_file)
    res = client.post(f"/api/rois/{roi_id}/analyses", json={"kind": "her2"})
    assert res.status_code == 202, res.text
    job = res.json()
    assert job["status"] == "queued"
    assert (job["slide_id"], job["roi_id"], job["roi_name"], job["roi_version"]) == (slide_id, roi_id, "tumour", 1)
    assert job["progress"] is None and job["result"] is None

    assert client.get(f"/api/analyses/{job['id']}").json()["id"] == job["id"]
    assert [j["id"] for j in client.get("/api/analyses", params={"slide_id": slide_id}).json()] == [job["id"]]
    assert client.get("/api/analyses", params={"roi_id": "nope"}).json() == []
    assert client.get("/api/analyses", params={"status": "queued"}).json()[0]["id"] == job["id"]

    assert client.post("/api/rois/nope/analyses", json={}).status_code == 404
    assert client.post(f"/api/rois/{roi_id}/analyses", json={"kind": "magic"}).status_code == 422
    assert client.get("/api/analyses/nope").status_code == 404


def test_geometry_is_a_snapshot(client: TestClient, tiff_file: Path) -> None:
    _, roi_id = make_roi(client, tiff_file)
    job = client.post(f"/api/rois/{roi_id}/analyses", json={}).json()
    moved = {**ROI, "geometry": {"type": "Polygon", "coordinates": [[[10, 10], [500, 10], [500, 300], [10, 300]]]}}
    assert client.put(f"/api/rois/{roi_id}", json=moved).json()["version"] == 2
    assert client.get(f"/api/analyses/{job['id']}").json()["roi_version"] == 1

    # Deleting the ROI keeps the analysis, only the link is dropped.
    assert client.delete(f"/api/rois/{roi_id}").status_code == 204
    kept = client.get(f"/api/analyses/{job['id']}").json()
    assert kept["roi_id"] is None and kept["roi_name"] == "tumour"


def test_cancel_and_delete(client: TestClient, tiff_file: Path) -> None:
    _, roi_id = make_roi(client, tiff_file)
    job = client.post(f"/api/rois/{roi_id}/analyses", json={}).json()
    canceled = client.post(f"/api/analyses/{job['id']}/cancel").json()
    assert canceled["status"] == "canceled" and canceled["finished_at"] is not None
    assert client.post(f"/api/analyses/{job['id']}/cancel").status_code == 409
    # No result for a job that never ran.
    assert client.get(f"/api/analyses/{job['id']}/heatmap").status_code == 404

    queued = client.post(f"/api/rois/{roi_id}/analyses", json={}).json()
    assert client.get(f"/api/analyses/{queued['id']}/heatmap").status_code == 409
    assert client.delete(f"/api/analyses/{queued['id']}").status_code == 204
    assert client.get(f"/api/analyses/{queued['id']}").status_code == 404


def test_deleting_slide_removes_its_analyses(client: TestClient, tiff_file: Path) -> None:
    slide_id, roi_id = make_roi(client, tiff_file)
    job = client.post(f"/api/rois/{roi_id}/analyses", json={}).json()
    assert client.delete(f"/api/slides/{slide_id}").status_code == 204
    assert client.get(f"/api/analyses/{job['id']}").status_code == 404
