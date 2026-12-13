"""
Selection of the reproductions affected by a change in scripts/run_reproductions.py.
"""

import zipfile

import numpy as np
from run_reproductions import check_outputs, reproduction_dirs, select


def names(changed):
    return {folder.name for folder in select(changed)}


def test_component_change_selects_importers():
    selected = names(["tencirlab/vmc.py"])
    assert {
        "2026_peps_tvmc_chern_edge",
        "2018_neural_quantum_tomography",
        "2022_rainbow_scars",
    } <= selected
    assert "2026_measurement_driven_shallow_iqp" not in selected


def test_tests_only_and_shared_changes():
    assert not names(["tests/test_vmc.py", "docs/vision.md"])
    assert len(select(["tencirlab/__init__.py"])) == len(reproduction_dirs())


def test_deleted_module_selects_all():
    assert len(select(["tencirlab/vmc/removed.py"])) == len(reproduction_dirs())


def test_check_outputs_requires_valid_declared_files(tmp_path):
    folder = tmp_path / "repro"
    folder.mkdir()
    (folder / "meta.yaml").write_text(
        "outputs:\n"
        "  - {target: fig1, path: outputs/fig1.png}\n"
        "  - {target: fig2, path: outputs/fig2.png}\n"
        "  - {target: summary, path: outputs/summary.json}\n"
        "  - {target: table, path: outputs/estimates.csv}\n"
        "  - {target: data, path: outputs/data.npz}\n"
    )
    out = tmp_path / "test_output"
    out.mkdir()
    assert not check_outputs(folder, out)
    (out / "fig1.png").write_bytes(b"png")
    (out / "fig2.png").write_bytes(b"png")
    (out / "summary.json").write_text('{"x": 1}')
    (out / "estimates.csv").write_text("n,value\n")
    np.savez(out / "data.npz", x=np.array([1.0]))
    # Header-only CSV must fail.
    assert not check_outputs(folder, out)
    (out / "estimates.csv").write_text("n,value\n8,0.5\n")
    # Unreadable fake NPZ member must fail.
    with zipfile.ZipFile(out / "data.npz", "w") as archive:
        archive.writestr("x.npy", b"data")
    assert not check_outputs(folder, out)
    np.savez(out / "data.npz", x=np.array([1.0]))
    assert check_outputs(folder, out)
    # Missing any non-exempt declared figure must fail.
    (out / "fig2.png").unlink()
    assert not check_outputs(folder, out)


def test_check_outputs_exempts_default_only_rydberg_comparisons(tmp_path):
    folder = tmp_path / "2025_rydberg_fragments"
    folder.mkdir()
    (folder / "meta.yaml").write_text(
        "outputs:\n"
        "  - {target: fig4, path: outputs/figure4.png}\n"
        "  - {target: cmp4, path: outputs/figure4_comparison.png}\n"
        "  - {target: cmp5, path: outputs/figure5_comparison.png}\n"
        "  - {target: data, path: outputs/observables.npz}\n"
    )
    out = tmp_path / "test_output"
    out.mkdir()
    (out / "figure4.png").write_bytes(b"png")
    np.savez(out / "observables.npz", x=np.array([1.0]))
    assert check_outputs(folder, out)
