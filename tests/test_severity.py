import numpy as np
import pandas as pd
import pytest
from src.severity import polygon_area, area_fraction, severity, summarize
from src.potholes_311 import analyze


def test_square_area():
    assert polygon_area([[0, 0], [10, 0], [10, 10], [0, 10]]) == pytest.approx(100)


def test_degenerate_polygon_is_zero():
    assert polygon_area([[0, 0], [5, 5]]) == 0


def test_area_fraction_of_frame():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert area_fraction(sq, 100, 100) == pytest.approx(0.01)


def test_area_fraction_rejects_bad_size():
    with pytest.raises(ValueError):
        area_fraction([[0, 0], [1, 0], [1, 1]], 0, 10)


@pytest.mark.parametrize("frac,level", [(0.001, "minor"), (0.01, "moderate"), (0.05, "severe")])
def test_severity_levels(frac, level):
    assert severity(frac) == level


def test_summarize_counts():
    assert summarize([0.001, 0.01, 0.05, 0.06]) == {"minor": 1, "moderate": 1, "severe": 2}


def test_311_analysis_on_tiny_sample():
    df = pd.DataFrame({
        "issue_id": range(6), "issue_type": ["Potholes"] * 6,
        "created_at": pd.to_datetime(["2015-03-01", "2016-04-02", "2016-04-03", "2017-03-05", "2018-01-01", "2019-06-01"]),
        "closed_at": pd.NaT, "is_closed": [1, 1, 1, 1, 0, 1], "days_to_close": [1, 2, 3, 40, None, 5],
        "hours_to_ack": [1] * 6, "address": ["1 A St", "1 a st", "2 B St", "", None, "3 C St"],
        "neighborhood": ["X"] * 6, "latitude": [42.33] * 6, "longitude": [-83.05] * 6, "report_source": ["direct"] * 6,
    })
    out = analyze(df)
    assert out["total_reports"] == 6
    assert out["repeat_address_reports"] == 2
    assert out["median_days_to_close"] == 3
    assert out["pct_over_30_days"] == 20.0


def test_source_of_groups_roboflow_copies():
    from src.data import source_of
    assert source_of("images95_jpg.rf.0bc8.jpg") == source_of("images95_jpg.rf.6de6.jpg") == "images95_jpg"
    assert source_of("youtube-33_jpg.rf.1.jpg") != source_of("youtube-34_jpg.rf.1.jpg")


def test_grouped_split_has_no_shared_photos(tmp_path, monkeypatch):
    import cv2
    import src.data as D
    monkeypatch.setattr(D, "DATA_DIR", tmp_path)
    monkeypatch.setattr(D, "CLEAN", tmp_path / "pothole-clean")
    raw = tmp_path / "pothole-seg"
    for split, names in {"train": ["a_jpg.rf.1.jpg", "a_jpg.rf.2.jpg", "b_jpg.rf.1.jpg", "c_jpg.rf.1.jpg",
                                   "d_jpg.rf.1.jpg", "e_jpg.rf.1.jpg"], "valid": ["a_jpg.rf.9.jpg", "f_jpg.rf.1.jpg"]}.items():
        (raw / split / "images").mkdir(parents=True)
        (raw / split / "labels").mkdir(parents=True)
        for n in names:
            cv2.imwrite(str(raw / split / "images" / n), np.zeros((8, 8, 3), np.uint8))
            (raw / split / "labels" / (n[:-4] + ".txt")).write_text("0 0 0 1 0 1 1")
    stats = D.grouped_split(raw)
    train = {D.source_of(p.name) for p in (D.CLEAN / "train" / "images").iterdir()}
    val = {D.source_of(p.name) for p in (D.CLEAN / "val" / "images").iterdir()}
    assert not train & val
    assert stats["sources"] == 6
    assert D.leakage(raw) == {"val_images": 2, "val_with_copy_in_train": 1}
