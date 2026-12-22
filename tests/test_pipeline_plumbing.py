import csv, importlib, re
from pathlib import Path
from src.run_benchmark import split_file

def test_converted_file_names_per_task():
    d = Path("data")
    assert split_file(d, "full", "train", 64).name == "airfrans_train_g64.npz"
    assert split_file(d, "reynolds", "test", 64).name == "airfrans_reynolds_test_g64.npz"
    assert split_file(d, "aoa", "train", 64).name == "airfrans_aoa_train_g64.npz"

def test_report_never_contains_placeholder_numbers(tmp_path, monkeypatch):
    mr = importlib.import_module("src.make_report")
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(mr, "ROOT", tmp_path); monkeypatch.setattr(mr, "R", tmp_path / "results")
    mr.main()
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "Not run yet" in text and not re.search(r"\[[XYZ]\]", text)

def test_report_summarises_benchmark_rows_as_mean_and_std(tmp_path, monkeypatch):
    mr = importlib.import_module("src.make_report")
    res = tmp_path / "results"; res.mkdir()
    cols = ["task", "seed", "base", "epochs", "n_train", "n_val", "n_test", "rel_l2_u", "rel_l2_v", "rel_l2_cp", "rel_l2_mean", "ms_per_sample", "checkpoint"]
    with open(res / "benchmark.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for s, e in enumerate([0.08, 0.06]): w.writerow(["full", s, 16, 100, 640, 160, 200, 0.01, 0.1, 0.1, e, 5.0, "x.pt"])
    monkeypatch.setattr(mr, "ROOT", tmp_path); monkeypatch.setattr(mr, "R", res)
    mr.main()
    assert "7.00 ± 1.41" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")
