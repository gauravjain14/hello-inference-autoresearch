"""A wrong label on a saved point is corrected by a later record, never by editing the ledger."""
from arc import app_api


def test_a_correction_replaces_only_the_named_points_mode():
    pts = [{"kind": "agentx_point", "tag": "a", "conc": 16, "mode": "fast"},
           {"kind": "agentx_point", "tag": "a", "conc": 1, "mode": "fast"},
           {"kind": "agentx_point_correction", "tag": "a", "conc": 16, "mode": "official (3600 s, 10 warmup/lane)", "why": "ran 3,626 s"}]
    out = app_api._corrected(pts)
    assert out[0]["mode"].startswith("official") and out[0]["corrected"] == "ran 3,626 s"
    assert out[1]["mode"] == "fast" and "corrected" not in out[1]



def test_the_page_gets_the_correction_with_the_point_and_the_first_label_stays():
    """The app shows why a point's mode changed and when, next to the settings as first recorded."""
    pts = [{"kind": "agentx_point", "tag": "a", "conc": 16, "mode": "fast", "settings": "fast (1200 s, 1 warmup/lane), trace x"},
           {"kind": "agentx_point_correction", "t": "2026-12-03T02:59:42-08:00", "tag": "a", "conc": 16,
            "mode": "official (3600 s, 10 warmup/lane)", "why": "asked for 3,600 s and ran 3,625.9 s"}]
    p = app_api._point(app_api._corrected(pts)[0], "ours")
    assert p["mode"] == "official" and p["settings"].startswith("fast (1200 s")
    assert p["correction"]["why"] == "asked for 3,600 s and ran 3,625.9 s" and p["correction"]["t"] > 0
    assert app_api._point(pts[0], "ours")["correction"] is None

def test_the_launcher_names_the_load_by_its_length():
    from infra.h200 import launch
    assert launch.run_mode(3600).startswith("official") and launch.run_mode(1200).startswith("fast (1200 s")
