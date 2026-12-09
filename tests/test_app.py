import io

import cv2
import numpy as np
import pytest


def png_bytes(width=64, height=64):
    ok, buf = cv2.imencode(".png", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def upload(client, route, data, filename="photo.png"):
    return client.post(route, data={"image": (io.BytesIO(data), filename)},
                       content_type="multipart/form-data")


def test_safe_path_accepts_paths_inside_project(app_module):
    p = app_module._safe_path_under_project("data/known_faces")
    assert p == app_module.PROJECT_ROOT / "data" / "known_faces"


@pytest.mark.parametrize("path", ["../outside", "/etc/passwd", "data/../../outside"])
def test_safe_path_rejects_paths_outside_project(app_module, path):
    with pytest.raises(ValueError, match="project root"):
        app_module._safe_path_under_project(path)


def test_health_reports_missing_gallery(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["known_faces_exists"] is False
    assert body["eval"]["api_enabled"] is False


@pytest.mark.parametrize("route", ["/api/count", "/api/count_people", "/api/recognize"])
def test_upload_routes_require_an_image_field(client, route):
    r = client.post(route, data={}, content_type="multipart/form-data")
    assert r.status_code == 400
    assert "image" in r.get_json()["error"]


@pytest.mark.parametrize("route", ["/api/count", "/api/count_people", "/api/recognize"])
def test_upload_routes_reject_unsupported_types(client, route):
    r = upload(client, route, b"GIF89a", filename="anim.gif")
    assert r.status_code == 400


def test_recognize_rejects_bytes_that_are_not_an_image(client):
    r = upload(client, "/api/recognize", b"not an image", filename="photo.jpg")
    assert r.status_code == 400
    assert r.get_json()["error"] == "Could not decode image"


def test_count_rejects_bytes_that_are_not_an_image(client):
    r = upload(client, "/api/count", b"not an image", filename="photo.jpg")
    assert r.status_code == 400


def test_recognize_without_gallery_is_unavailable_not_a_match(client):
    r = upload(client, "/api/recognize", png_bytes())
    assert r.status_code == 503
    assert "known_faces" in r.get_json()["error"]


def test_count_on_blank_image_finds_no_faces(client):
    r = upload(client, "/api/count", png_bytes(320, 240))
    assert r.status_code == 200
    body = r.get_json()
    assert body["count"] == 0
    assert body["image"].startswith("data:image/jpeg;base64,")


def test_count_people_on_blank_image_finds_nobody(client):
    r = upload(client, "/api/count_people", png_bytes(320, 240))
    assert r.status_code == 200
    assert r.get_json()["count"] == 0


def test_server_side_eval_is_off_by_default(client):
    assert client.post("/api/eval_face", json={}).status_code == 403
    assert client.post("/api/eval_person", json={}).status_code == 403


def test_uploads_over_16_mb_are_refused(client):
    r = upload(client, "/api/count", b"\0" * (16 * 1024 * 1024 + 1))
    assert r.status_code == 413
