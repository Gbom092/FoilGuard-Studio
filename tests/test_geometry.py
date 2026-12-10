"""Testes de leitura, validação e caracterização de geometrias."""

from __future__ import annotations

import numpy as np
import pytest

from xfoil.geometry import Airfoil, GeometryError, load_airfoil_folder


class TestLoading:
    """Leitura de arquivos e formatos."""

    def test_naca4_generation(self):
        foil = Airfoil.naca4("2412")
        assert foil.n_points > 100
        assert foil.max_thickness() == pytest.approx(0.12, abs=0.006)
        assert foil.max_camber() == pytest.approx(0.02, abs=0.004)
        assert foil.max_camber_position() == pytest.approx(0.40, abs=0.08)

    def test_naca4_invalid_digits(self):
        with pytest.raises(GeometryError):
            Airfoil.naca4("241")

    def test_selig_roundtrip(self, tmp_path):
        original = Airfoil.naca4("4412").normalize()
        path = original.to_dat(tmp_path / "p.dat")
        reloaded = Airfoil.from_file(path).normalize()
        assert reloaded.n_points == original.n_points
        assert reloaded.max_thickness() == pytest.approx(original.max_thickness(), abs=1e-6)

    def test_lednicer_format(self, tmp_path):
        """Formato Lednicer explícito (cabeçalho com contagens) é reconhecido."""
        foil = Airfoil.naca4("2412").normalize()
        upper, lower = foil.surfaces()
        lines = ["NACA 2412", f"  {len(upper)}.  {len(lower)}.", ""]
        lines += [f"{x:.6f} {y:.6f}" for x, y in upper]
        lines.append("")
        lines += [f"{x:.6f} {y:.6f}" for x, y in lower]
        path = tmp_path / "lednicer.dat"
        path.write_text("\n".join(lines))

        loaded = Airfoil.from_file(path).normalize()
        assert loaded.max_thickness() == pytest.approx(foil.max_thickness(), abs=1e-3)
        # Deve estar em ordem Selig: começa no bordo de fuga.
        assert loaded.x[0] > 0.9

    def test_missing_file(self):
        with pytest.raises(GeometryError):
            Airfoil.from_file("nao_existe_xyz.dat")

    def test_folder_loading_reports_failures(self, tmp_path):
        Airfoil.naca4("2412").to_dat(tmp_path / "bom.dat")
        (tmp_path / "ruim.dat").write_text("lixo\nsem\nnumeros\n")

        airfoils, failures = load_airfoil_folder(tmp_path)
        assert len(airfoils) == 1
        assert len(failures) == 1
        assert "ruim.dat" == failures[0][0]


class TestValidation:
    """Validação e reparo automático."""

    def test_valid_geometry_passes(self, naca2412):
        report = naca2412.validate()
        assert report.valid
        assert not report.issues

    def test_duplicate_points_removed(self):
        foil = Airfoil.naca4("2412")
        coords = np.vstack([foil.coords[:50], foil.coords[49:50], foil.coords[50:]])
        duplicated = Airfoil("dup", coords)
        report = duplicated.validate(repair=True)
        assert report.valid
        assert any("duplicado" in r for r in report.repairs)

    def test_nan_points_removed(self):
        foil = Airfoil.naca4("2412")
        coords = foil.coords.copy()
        coords[30] = [np.nan, np.nan]
        report = Airfoil("nan", coords).validate(repair=True)
        assert report.valid
        assert any("NaN" in r for r in report.repairs)

    def test_open_trailing_edge_closed(self):
        foil = Airfoil.naca4("2412").normalize()
        coords = foil.coords.copy()
        # Abertura realista de bordo de fuga (~0.2% da corda no total).
        coords[0, 1] += 0.001
        coords[-1, 1] -= 0.001
        opened = Airfoil("aberto", coords)
        assert opened.trailing_edge_thickness() > 1e-3

        report = opened.validate(repair=True)
        assert report.valid
        assert opened.trailing_edge_thickness() < 1e-6

    def test_too_few_points_rejected(self):
        coords = np.array([[1.0, 0.0], [0.5, 0.05], [0.0, 0.0], [0.5, -0.05], [1.0, 0.0]])
        report = Airfoil("curto", coords).validate()
        assert not report.valid
        assert any("pontos" in issue for issue in report.issues)

    def test_self_intersection_detected(self):
        foil = Airfoil.naca4("2412").normalize()
        upper, lower = foil.surfaces()
        # Empurra o intradorso acima do extradorso no meio da corda.
        lower[len(lower) // 2, 1] += 0.30
        crossed = Airfoil("cruzado", np.vstack([upper[::-1], lower[1:]]))
        assert crossed.has_self_intersection()
        assert not crossed.validate(repair=True).valid

    def test_implausible_thickness_rejected(self):
        foil = Airfoil.naca4("2412").normalize()
        coords = foil.coords.copy()
        coords[:, 1] *= 6.0  # espessura ~72% da corda
        report = Airfoil("gordo", coords).validate(repair=True)
        assert not report.valid


class TestNormalizationAndMetrics:
    """Normalização geométrica e descritores."""

    def test_normalize_scales_and_rotates(self):
        foil = Airfoil.naca4("2412")
        coords = foil.coords.copy()
        # Escala 3x, rotaciona 12° e translada.
        angle = np.radians(12.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        transformed = (coords * 3.0) @ rotation.T + np.array([5.0, -2.0])

        restored = Airfoil("t", transformed).normalize()
        assert restored.x.min() == pytest.approx(0.0, abs=1e-6)
        assert restored.x.max() == pytest.approx(1.0, abs=1e-6)
        assert restored.max_thickness() == pytest.approx(foil.max_thickness(), abs=1e-3)

    def test_geometric_summary_keys(self, naca2412):
        summary = naca2412.geometric_summary()
        for key in (
            "max_thickness", "max_thickness_pos", "max_camber",
            "le_radius", "te_thickness", "area",
        ):
            assert key in summary
        assert summary["le_radius"] > 0.0
        assert 0.0 < summary["area"] < 0.2

    def test_symmetric_airfoil_has_zero_camber(self):
        foil = Airfoil.naca4("0012").normalize()
        assert abs(foil.max_camber()) < 1e-6

    def test_resample_preserves_shape(self, naca2412):
        resampled = naca2412.resample(80)
        assert resampled.n_points == 159
        assert resampled.max_thickness() == pytest.approx(
            naca2412.max_thickness(), abs=2e-3
        )

    def test_surfaces_ordering(self, naca2412):
        upper, lower = naca2412.surfaces()
        assert upper[0, 0] == pytest.approx(0.0, abs=1e-9)
        assert upper[-1, 0] == pytest.approx(1.0, abs=1e-9)
        assert np.all(np.diff(upper[:, 0]) >= -1e-9)
        assert np.mean(upper[:, 1]) > np.mean(lower[:, 1])


class TestDeduplication:
    """Geometrias repetidas são carregadas uma única vez."""

    def test_identical_files_loaded_once(self, tmp_path):
        foil = Airfoil.naca4("2412")
        foil.to_dat(tmp_path / "perfil_a.dat")
        foil.to_dat(tmp_path / "perfil_b.dat")

        airfoils, occurrences = load_airfoil_folder(tmp_path)
        assert len(airfoils) == 1
        assert any("duplicata" in reason for _, reason in occurrences)

    def test_same_shape_different_point_count(self, tmp_path):
        """A comparação é pela forma, não pelo arquivo nem pelo nº de pontos."""
        foil = Airfoil.naca4("4412").normalize()
        foil.to_dat(tmp_path / "denso.dat")
        foil.resample(110).to_dat(tmp_path / "esparso.dat")

        airfoils, occurrences = load_airfoil_folder(tmp_path)
        assert len(airfoils) == 1
        assert any("duplicata" in reason for _, reason in occurrences)

    def test_same_shape_other_format(self, tmp_path):
        """Selig e Lednicer do mesmo perfil contam como uma geometria só."""
        foil = Airfoil.naca4("2412").normalize()
        foil.to_dat(tmp_path / "selig.dat")

        upper, lower = foil.surfaces()
        lines = ["NACA 2412", f"  {len(upper)}.  {len(lower)}.", ""]
        lines += [f"{x:.8f} {y:.8f}" for x, y in upper]
        lines.append("")
        lines += [f"{x:.8f} {y:.8f}" for x, y in lower]
        (tmp_path / "lednicer.dat").write_text("\n".join(lines))

        airfoils, _ = load_airfoil_folder(tmp_path)
        assert len(airfoils) == 1

    def test_distinct_profiles_all_kept(self, tmp_path):
        for digits in ("2412", "4412", "6412", "0012"):
            Airfoil.naca4(digits).to_dat(tmp_path / f"naca{digits}.dat")
        airfoils, occurrences = load_airfoil_folder(tmp_path)
        assert len(airfoils) == 4
        assert not occurrences

    def test_similar_but_different_profiles_kept(self, tmp_path):
        """Perfis próximos, mas distintos, não podem ser fundidos."""
        Airfoil.naca4("2412").to_dat(tmp_path / "a.dat")
        Airfoil.naca4("2413").to_dat(tmp_path / "b.dat")
        airfoils, _ = load_airfoil_folder(tmp_path)
        assert len(airfoils) == 2

    def test_deduplication_can_be_disabled(self, tmp_path):
        foil = Airfoil.naca4("2412")
        foil.to_dat(tmp_path / "x.dat")
        foil.to_dat(tmp_path / "y.dat")
        airfoils, _ = load_airfoil_folder(tmp_path, deduplicate=False)
        assert len(airfoils) == 2

    def test_shape_distance_is_stable_and_discriminating(self):
        a = Airfoil.naca4("2412").normalize()
        b = Airfoil.naca4("2412").normalize()
        c = Airfoil.naca4("4412").normalize()
        assert a.shape_distance(b) == pytest.approx(0.0, abs=1e-12)
        assert a.shape_distance(c) > 1e-2
