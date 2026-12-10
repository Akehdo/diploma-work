from __future__ import annotations

import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from tests.conftest import write_tiled_tiff


def upload(client: TestClient, path: Path, filename: str | None = None):
    return client.post(
        "/api/slides",
        params={"filename": filename or path.name},
        content=path.read_bytes(),
        headers={"Content-Type": "application/octet-stream"},
    )


def test_upload_metadata_thumbnail_and_tiles(client: TestClient, tiff_file: Path) -> None:
    res = upload(client, tiff_file)
    assert res.status_code == 201, res.text
    slide = res.json()
    assert (slide["width"], slide["height"]) == (1200, 900)
    assert (slide["viewer_width"], slide["viewer_height"]) == (1200, 900)
    assert slide["source"] == "upload"

    sid = slide["id"]
    assert client.get("/api/slides").json()[0]["id"] == sid
    assert client.get(f"/api/slides/{sid}/thumbnail.jpg").headers["content-type"] == "image/jpeg"

    dzi = client.get(f"/api/slides/{sid}/image.dzi")
    assert dzi.status_code == 200
    assert 'Width="1200"' in dzi.text and 'Height="900"' in dzi.text

    tile = client.get(f"/api/slides/{sid}/image_files/0/0_0.jpeg")
    assert tile.status_code == 200 and tile.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/slides/{sid}/image_files/99/0_0.jpeg").status_code == 404


def test_upload_rejects_bad_files(client: TestClient, tmp_path: Path) -> None:
    junk = tmp_path / "junk.svs"
    junk.write_bytes(b"not a slide")
    assert upload(client, junk).status_code == 422
    assert upload(client, junk, "notes.txt").status_code == 415
    assert client.get("/api/slides").json() == []


def test_zip_upload_finds_slide(client: TestClient, tiff_file: Path, tmp_path: Path) -> None:
    archive = tmp_path / "case.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(tiff_file, "case/sample.tif")
        zf.writestr("case/readme.txt", "hello")
    res = upload(client, archive)
    assert res.status_code == 201, res.text
    assert res.json()["width"] == 1200


def test_zip_with_path_traversal_is_rejected(client: TestClient, tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.tif", "x")
    assert upload(client, archive).status_code == 422


def test_library_import(client: TestClient, settings: Settings) -> None:
    write_tiled_tiff(settings.library_dir / "set" / "lib.tif")
    entries = client.get("/api/library").json()
    assert entries == [{"path": "set/lib.tif", "registered": False}]

    res = client.post("/api/slides/import", json={"path": "set/lib.tif"})
    assert res.status_code == 201, res.text
    assert res.json()["source"] == "library"
    assert client.post("/api/slides/import", json={"path": "set/lib.tif"}).status_code == 409
    assert client.post("/api/slides/import", json={"path": "../outside.tif"}).status_code == 404
    assert client.get("/api/library").json()[0]["registered"] is True

    # Deleting a library slide keeps the original file.
    client.delete(f"/api/slides/{res.json()['id']}")
    assert (settings.library_dir / "set" / "lib.tif").is_file()


def test_roi_crud_and_versioning(client: TestClient, tiff_file: Path, settings: Settings) -> None:
    sid = upload(client, tiff_file).json()["id"]
    rect = {"kind": "rectangle", "name": "tumour",
            "geometry": {"type": "Polygon",
                         "coordinates": [[[100, 100], [300, 100], [300, 200], [100, 200]]]}}
    res = client.post(f"/api/slides/{sid}/rois", json=rect)
    assert res.status_code == 201, res.text
    roi = res.json()
    assert roi["area_px"] == 20000
    assert roi["bbox"] == [100, 100, 300, 200]
    assert roi["geometry"]["coordinates"][0][-1] == [100, 100]  # ring closed
    assert roi["version"] == 1

    # Renaming keeps the version, changing geometry bumps it.
    renamed = client.put(f"/api/rois/{roi['id']}", json={**rect, "name": "renamed"}).json()
    assert renamed["version"] == 1 and renamed["name"] == "renamed"
    moved = {**rect, "geometry": {"type": "Polygon",
                                  "coordinates": [[[0, 0], [50, 0], [50, 50]]]}}
    assert client.put(f"/api/rois/{roi['id']}", json=moved).json()["version"] == 2

    outside = {**rect, "geometry": {"type": "Polygon",
                                    "coordinates": [[[0, 0], [5000, 0], [5000, 10]]]}}
    assert client.post(f"/api/slides/{sid}/rois", json=outside).status_code == 422
    degenerate = {**rect, "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 1]]]}}
    assert client.post(f"/api/slides/{sid}/rois", json=degenerate).status_code == 422

    assert len(client.get(f"/api/slides/{sid}/rois").json()) == 1
    assert client.get(f"/api/slides/{sid}").json()["roi_count"] == 1
    assert client.delete(f"/api/rois/{roi['id']}").status_code == 204
    assert client.get(f"/api/slides/{sid}/rois").json() == []

    # Deleting an uploaded slide removes its files.
    assert client.delete(f"/api/slides/{sid}").status_code == 204
    assert not (settings.slides_dir / sid).exists()


def test_roi_label_review_and_author(client: TestClient, tiff_file: Path) -> None:
    sid = upload(client, tiff_file).json()["id"]
    ring = {"type": "Polygon", "coordinates": [[[100, 100], [300, 100], [300, 200], [100, 200]]]}
    plain = client.post(f"/api/slides/{sid}/rois", json={"kind": "rectangle", "geometry": ring}).json()
    assert (plain["label"], plain["review"], plain["author"]) == ("analysis", "verified", "")

    draft = client.post(
        f"/api/slides/{sid}/rois",
        json={"kind": "rectangle", "geometry": ring, "label": "tumor", "review": "draft", "author": "claude"},
    ).json()
    assert (draft["label"], draft["review"], draft["author"]) == ("tumor", "draft", "claude")

    # An update without these fields keeps them; review can be changed alone.
    kept = client.put(f"/api/rois/{draft['id']}", json={"kind": "rectangle", "geometry": ring, "name": "x"}).json()
    assert (kept["label"], kept["review"], kept["author"]) == ("tumor", "draft", "claude")
    verified = client.put(
        f"/api/rois/{draft['id']}", json={"kind": "rectangle", "geometry": ring, "review": "verified"}
    ).json()
    assert verified["review"] == "verified" and verified["version"] == kept["version"]

    bad = {"kind": "rectangle", "geometry": ring, "label": "stroma"}
    assert client.post(f"/api/slides/{sid}/rois", json=bad).status_code == 422


def test_missing_columns_are_added(tmp_path: Path) -> None:
    from sqlalchemy import create_engine, inspect, text

    from app.db import add_missing_columns, init_engine

    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    old = create_engine(url)
    with old.begin() as conn:
        # The rois table as it was before label / review / author.
        conn.execute(text(
            "CREATE TABLE rois (id VARCHAR(32) PRIMARY KEY, slide_id VARCHAR(32), name VARCHAR(255), "
            "kind VARCHAR(16), geometry JSON, version INTEGER, min_x FLOAT, min_y FLOAT, max_x FLOAT, "
            "max_y FLOAT, area_px FLOAT, created_at DATETIME, updated_at DATETIME)"
        ))
        conn.execute(text("INSERT INTO rois (id, slide_id, name, kind) VALUES ('r1', 's1', '', 'rectangle')"))
    old.dispose()

    engine = init_engine(url)
    columns = {c["name"] for c in inspect(engine).get_columns("rois")}
    assert {"label", "review", "author"} <= columns
    with engine.connect() as conn:
        row = conn.execute(text("SELECT label, review, author FROM rois WHERE id = 'r1'")).one()
    assert tuple(row) == ("analysis", "verified", "")
    assert add_missing_columns(engine) == []
