import csv
import io
import re

import pytest

from app.services.screening import InputError, parse_dot, read_upload

UPLOAD = (
    "Your reference,US DOT Number\n"
    "A,2909719\n"      # scored, Very Low
    "B,299073\n"       # scored, Very High
    "C,2909719\n"      # duplicate of row 2
    "D,not-a-dot\n"    # invalid
    "E,1000004\n"      # in census, no 2025 inspection
    "F,99999998\n"     # not in census
    "G,USDOT 2412786\n"  # scored, prefix accepted
)


@pytest.mark.parametrize("value, expected", [
    ("2909719", 2909719), (" 2909719 ", 2909719), ("USDOT 2909719", 2909719), ("DOT#299073", 299073),
    ("2909719.0", 2909719), ("00123", 123), ("1,234", 1234),
    ("abc", None), ("0", None), ("", None), ("123456789", None), ("12.5", None),
])
def test_parse_dot(value, expected):
    assert parse_dot(value) == expected


def test_usdot_column_is_found_by_name():
    frame, column = read_upload(b"Name,USDOT\nX,1\n", 100)
    assert column == "USDOT"


def test_headerless_single_column_keeps_first_row():
    frame, column = read_upload(b"2909719\n299073\n", 100)
    assert frame[column].tolist() == ["2909719", "299073"]


def test_missing_usdot_column_is_rejected():
    with pytest.raises(InputError, match="No USDOT column"):
        read_upload(b"Name,City\nX,Y\n", 100)


def test_row_limit():
    with pytest.raises(InputError, match="limit"):
        read_upload(b"USDOT\n1\n2\n3\n", 2)


def _upload(client, text=UPLOAD, name="book.csv"):
    response = client.post("/screening", data={"file": (io.BytesIO(text.encode()), name)},
                           content_type="multipart/form-data")
    assert response.status_code == 302, response.data
    return response.headers["Location"]


def test_upload_validates_and_scores(viewer_client):
    job_url = _upload(viewer_client)
    page = viewer_client.get(job_url).get_data(as_text=True)
    for stat in ("<strong>7</strong> rows", "<strong>3</strong> scored", "<strong>2</strong> not scored",
                 "<strong>1</strong> duplicates", "<strong>1</strong> invalid"):
        assert stat in page

    issues = list(csv.DictReader(io.StringIO(viewer_client.get(f"{job_url}/issues.csv").get_data(as_text=True).lstrip("\ufeff"))))
    by_row = {int(r["Row"]): r["Issue"] for r in issues}
    assert by_row[4] == "Duplicate of row 2"
    assert by_row[5] == "Not a valid USDOT number"
    assert "no 2025 inspection" in by_row[6]
    assert "not found in the FMCSA census" in by_row[7]


def test_rows_filter_and_sort(viewer_client):
    job_url = _upload(viewer_client)
    data = viewer_client.get(f"{job_url}/rows?sort=probability&dir=desc").get_json()
    assert data["total"] == 3
    assert [r["dot_id"] for r in data["rows"]][0] == 299073
    flagged = viewer_client.get(f"{job_url}/rows?alert=yes").get_json()
    assert all(r["probability"] >= 0.25 and r["alert"] for r in flagged["rows"])
    named = viewer_client.get(f"{job_url}/rows?q=millennium").get_json()
    assert [r["dot_id"] for r in named["rows"]] == [2909719]


def test_export_has_caveat_and_carries_input_columns(viewer_client):
    job_url = _upload(viewer_client)
    text = viewer_client.get(f"{job_url}/export.csv").get_data(as_text=True).lstrip("\ufeff")
    first, rest = text.split("\n", 1)
    assert "not for live underwriting or pricing" in first
    rows = list(csv.DictReader(io.StringIO(rest)))
    assert len(rows) == 3
    assert rows[0]["USDOT"] == "299073" and rows[0]["Review alert"] == "Yes"
    assert {r["input: Your reference"] for r in rows} == {"A", "B", "G"}


def test_threshold_applies_to_existing_lists(admin_client):
    job_url = _upload(admin_client)
    before = admin_client.get(f"{job_url}/rows?alert=yes").get_json()["total"]
    admin_client.post("/admin/settings", data={"threshold": "0.10"})
    after = admin_client.get(f"{job_url}/rows?alert=yes").get_json()["total"]
    assert after >= before
    assert all(r["alert"] == (r["probability"] >= 0.10)
               for r in admin_client.get(f"{job_url}/rows").get_json()["rows"])
    admin_client.post("/admin/settings", data={"threshold": "0.25"})


def test_pasted_list(viewer_client):
    response = viewer_client.post("/screening", data={"dots": "2909719, 299073\n2412786"})
    assert response.status_code == 302
    data = viewer_client.get(f"{response.headers['Location']}/rows").get_json()
    assert data["total"] == 3


def test_lists_are_private_to_their_owner(app, viewer_client):
    from tests.conftest import login

    job_url = _upload(viewer_client)
    other = login(app.test_client(), "wendy")
    assert other.get(job_url).status_code == 404
    assert other.get(f"{job_url}/export.csv").status_code == 404
    admin = login(app.test_client(), "alice")
    assert admin.get(job_url).status_code == 200


def test_upload_errors_are_shown(viewer_client):
    response = viewer_client.post("/screening", data={"file": (io.BytesIO(b"Name,City\nX,Y\n"), "bad.csv")},
                                  content_type="multipart/form-data")
    assert response.status_code == 400
    assert "No USDOT column found" in response.get_data(as_text=True)
