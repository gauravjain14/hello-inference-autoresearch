"""The DSv4.1 H200 floor script takes its bandwidth and peak from a probe result, else the datasheet, labelled
(docs/hardware_bringup.md)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "h200"))
import floors as h200  # noqa: E402


def test_datasheet_numbers_are_labelled():
    r = h200.floors(16, 100000, 5, 3.51)
    assert r["hardware"]["hbm_tbs"] == {"value": 4.8, "source": "datasheet peak, not measured"}


def test_a_probe_result_replaces_the_datasheet(tmp_path):
    p = tmp_path / "hwprobe.json"
    p.write_text(json.dumps({"hbm": {"tbs": 4.0}, "gemm": {"bf16": {"supported": True, "tflops": 700.0}}}))
    hw = h200.hardware(str(p))
    meas = h200.floors(16, 100000, 5, 3.51, hw=hw)
    sheet = h200.floors(16, 100000, 5, 3.51)
    assert meas["hardware"]["hbm_tbs"] == {"value": 4.0, "source": f"measured ({p})"}
    assert meas["floor_ms"]["total_bandwidth"] == pytest.approx(sheet["floor_ms"]["total_bandwidth"] * 4.8 / 4.0,
                                                                rel=1e-3)
