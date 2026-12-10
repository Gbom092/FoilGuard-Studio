"""Leitura, validação, reparo e caracterização de geometrias de perfis.

O tipo central é :class:`Airfoil`, que armazena as coordenadas na convenção do
XFOIL (**ordem Selig**: do bordo de fuga, pelo extradorso, até o bordo de
ataque, e de volta pelo intradorso até o bordo de fuga).

O módulo suporta os dois formatos usuais de arquivo ``.dat``:

* **Selig** — uma única sequência contínua de pontos na ordem acima.
* **Lednicer** — cabeçalho com as contagens de pontos de cada superfície,
  seguido de extradorso e intradorso, ambos do bordo de ataque para o de fuga.

A detecção do formato é automática e baseada na monotonicidade de ``x``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Tolerância para considerar dois pontos coincidentes.
DUPLICATE_TOL = 1e-9
#: Espessura de bordo de fuga acima da qual o perfil é considerado "aberto".
OPEN_TE_TOL = 1e-4
#: Número mínimo de pontos aceitável.
MIN_POINTS = 20
#: Desvio máximo, em frações da corda, abaixo do qual duas geometrias são
#: consideradas o mesmo perfil. 1e-3 c equivale a 0,25 mm numa corda de 250 mm —
#: abaixo de qualquer tolerância de fabricação de aeromodelo, e uma ordem de
#: grandeza menor que a diferença entre perfis genuinamente distintos (um NACA
#: 2412 e um 2413 diferem em 1e-2 c).
DUPLICATE_SHAPE_TOL = 1e-3


class GeometryError(ValueError):
    """Erro irrecuperável de geometria."""


@dataclass
class ValidationReport:
    """Resultado da validação de uma geometria.

    Attributes:
        valid: ``True`` se a geometria pode ser analisada.
        issues: Problemas detectados que impedem o uso.
        repairs: Correções aplicadas automaticamente.
        warnings: Observações que não impedem a análise.
    """

    valid: bool = True
    issues: List[str] = field(default_factory=list)
    repairs: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def add_issue(self, message: str) -> None:
        self.valid = False
        self.issues.append(message)

    def summary(self) -> str:
        parts = []
        if self.issues:
            parts.append("problemas: " + "; ".join(self.issues))
        if self.repairs:
            parts.append("reparos: " + "; ".join(self.repairs))
        if self.warnings:
            parts.append("avisos: " + "; ".join(self.warnings))
        return " | ".join(parts) if parts else "geometria válida"


class Airfoil:
    """Geometria de um perfil aerodinâmico 2D.

    As coordenadas são mantidas normalizadas: corda unitária, bordo de ataque em
    ``x = 0`` e bordo de fuga em ``x = 1``, ordem Selig.

    Attributes:
        name: Nome do perfil.
        coords: Array ``(N, 2)`` com as coordenadas.
        source: Caminho de origem, se aplicável.
    """

    __slots__ = ("name", "coords", "source", "_cache")

    def __init__(
        self,
        name: str,
        coords: np.ndarray,
        source: Optional[Path] = None,
    ) -> None:
        arr = np.asarray(coords, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise GeometryError(f"{name}: coordenadas devem ter formato (N, 2).")
        self.name = name
        self.coords = arr
        self.source = Path(source) if source else None
        self._cache: dict = {}

    # ------------------------------------------------------------------ #
    # Construção
    # ------------------------------------------------------------------ #
    @classmethod
    def from_file(cls, path: Path | str) -> "Airfoil":
        """Carrega um perfil de arquivo ``.dat``/``.txt``/``.csv``.

        Args:
            path: Caminho do arquivo.

        Returns:
            Instância de :class:`Airfoil` (ainda não normalizada).

        Raises:
            GeometryError: Arquivo inexistente, vazio ou ilegível.
        """
        path = Path(path)
        if not path.is_file():
            raise GeometryError(f"Arquivo não encontrado: {path}")

        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        name, points = _parse_dat_lines(raw_lines, fallback_name=path.stem)
        if len(points) < 3:
            raise GeometryError(f"{path.name}: menos de 3 pontos legíveis.")
        coords = np.asarray(points, dtype=float)
        coords = _ensure_selig_order(coords)
        return cls(name=name or path.stem, coords=coords, source=path)

    @classmethod
    def from_arrays(
        cls, name: str, x: Sequence[float], y: Sequence[float]
    ) -> "Airfoil":
        """Cria um perfil a partir de vetores ``x`` e ``y``."""
        coords = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
        return cls(name=name, coords=coords)

    @classmethod
    def naca4(cls, digits: str, n_points: int = 160) -> "Airfoil":
        """Gera um perfil NACA de 4 dígitos (útil em testes e como semente).

        Args:
            digits: Quatro dígitos, ex. ``"2412"``.
            n_points: Número de pontos por superfície.

        Returns:
            Perfil em ordem Selig.
        """
        if len(digits) != 4 or not digits.isdigit():
            raise GeometryError("NACA 4 dígitos requer exatamente 4 dígitos.")
        m = int(digits[0]) / 100.0
        p = int(digits[1]) / 10.0
        t = int(digits[2:]) / 100.0

        beta = np.linspace(0.0, math.pi, n_points)
        x = 0.5 * (1.0 - np.cos(beta))  # distribuição cosseno (refina BA e BF)

        yt = 5 * t * (
            0.2969 * np.sqrt(np.clip(x, 0, None))
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1036 * x**4  # coeficiente fechado (TE de espessura nula)
        )
        if m > 0 and p > 0:
            yc = np.where(
                x < p,
                m / p**2 * (2 * p * x - x**2),
                m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2),
            )
            dyc = np.where(
                x < p,
                2 * m / p**2 * (p - x),
                2 * m / (1 - p) ** 2 * (p - x),
            )
        else:
            yc = np.zeros_like(x)
            dyc = np.zeros_like(x)

        theta = np.arctan(dyc)
        xu, yu = x - yt * np.sin(theta), yc + yt * np.cos(theta)
        xl, yl = x + yt * np.sin(theta), yc - yt * np.cos(theta)

        upper = np.column_stack([xu, yu])[::-1]      # TE -> LE
        lower = np.column_stack([xl, yl])[1:]        # LE -> TE
        coords = np.vstack([upper, lower])
        return cls(name=f"NACA{digits}", coords=coords)

    def copy(self, name: Optional[str] = None) -> "Airfoil":
        """Cópia independente, opcionalmente renomeada."""
        return Airfoil(name or self.name, self.coords.copy(), self.source)

    # ------------------------------------------------------------------ #
    # Acesso básico
    # ------------------------------------------------------------------ #
    @property
    def x(self) -> np.ndarray:
        """Coordenadas x."""
        return self.coords[:, 0]

    @property
    def y(self) -> np.ndarray:
        """Coordenadas y."""
        return self.coords[:, 1]

    @property
    def n_points(self) -> int:
        """Número de pontos."""
        return int(self.coords.shape[0])

    def le_index(self) -> int:
        """Índice do ponto de bordo de ataque (mínimo de x)."""
        return int(np.argmin(self.coords[:, 0]))

    def surfaces(self) -> Tuple[np.ndarray, np.ndarray]:
        """Separa extradorso e intradorso.

        Returns:
            Tupla ``(upper, lower)``, ambos ordenados do bordo de ataque para o
            bordo de fuga, com o ponto de bordo de ataque incluído nos dois.
        """
        i = self.le_index()
        upper = self.coords[: i + 1][::-1]   # inverte: LE -> TE
        lower = self.coords[i:]              # já é LE -> TE
        return upper, lower

    # ------------------------------------------------------------------ #
    # Normalização e reparo
    # ------------------------------------------------------------------ #
    def normalize(self) -> "Airfoil":
        """Normaliza para corda unitária com bordo de ataque na origem.

        O bordo de ataque é definido como o ponto mais distante do ponto médio
        do bordo de fuga (definição robusta, insensível a arredondamentos), e a
        geometria é transladada, rotacionada e escalada para a corda unitária.

        Returns:
            ``self``, modificado in place.
        """
        c = self.coords
        te = 0.5 * (c[0] + c[-1])
        distances = np.hypot(c[:, 0] - te[0], c[:, 1] - te[1])
        le = c[int(np.argmax(distances))]

        chord_vec = te - le
        chord = float(np.hypot(*chord_vec))
        if chord < 1e-9:
            raise GeometryError(f"{self.name}: corda degenerada.")

        angle = math.atan2(chord_vec[1], chord_vec[0])
        cos_a, sin_a = math.cos(-angle), math.sin(-angle)
        shifted = c - le
        rotated = np.column_stack(
            [
                shifted[:, 0] * cos_a - shifted[:, 1] * sin_a,
                shifted[:, 0] * sin_a + shifted[:, 1] * cos_a,
            ]
        )
        self.coords = rotated / chord
        self._cache.clear()
        return self

    def remove_duplicates(self, tol: float = DUPLICATE_TOL) -> int:
        """Remove pontos consecutivos coincidentes.

        Returns:
            Número de pontos removidos.
        """
        c = self.coords
        keep = np.ones(len(c), dtype=bool)
        deltas = np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1]))
        keep[1:] = deltas > tol
        removed = int((~keep).sum())
        if removed:
            self.coords = c[keep]
            self._cache.clear()
        return removed

    def close_trailing_edge(self, max_gap: float = OPEN_TE_TOL) -> bool:
        """Fecha um bordo de fuga aberto preservando a linha de curvatura média.

        A correção age sobre a **distribuição de espessura**, não sobre cada
        superfície isoladamente::

            t'(x) = max(0, t(x) - g · x²)

        onde ``g`` é a abertura do bordo de fuga. O peso ``x²`` concentra a
        correção no bordo de fuga e vai a zero (com derivada nula) no bordo de
        ataque, evitando degrau geométrico. O ``max(0, ·)`` é essencial: sem
        ele, uma abertura maior que a espessura local faria as superfícies se
        cruzarem — trocando um bordo de fuga aberto por uma geometria inválida.

        A linha de curvatura média é preservada exatamente, de modo que o
        comportamento de sustentação do perfil não é alterado pela correção.

        Args:
            max_gap: Abertura acima da qual o fechamento é aplicado.

        Returns:
            ``True`` se houve correção.
        """
        gap = float(abs(self.coords[0, 1] - self.coords[-1, 1]))
        gap += float(abs(self.coords[0, 0] - self.coords[-1, 0]))
        if gap <= max_gap:
            return False

        n = max(120, self.n_points // 2)
        xs, thickness, camber = self.thickness_distribution(n)
        corrected = np.maximum(0.0, thickness - gap * xs**2)

        upper = np.column_stack([xs, camber + corrected / 2.0])
        lower = np.column_stack([xs, camber - corrected / 2.0])
        self.coords = np.vstack([upper[::-1], lower[1:]])
        self._cache.clear()
        logger.debug("%s: bordo de fuga fechado (gap=%.2e).", self.name, gap)
        return True

    def validate(self, repair: bool = True) -> ValidationReport:
        """Valida (e opcionalmente repara) a geometria.

        Verificações realizadas:

        * número mínimo de pontos;
        * valores NaN/infinitos;
        * pontos duplicados consecutivos;
        * bordo de fuga aberto;
        * coordenadas fora da faixa esperada após normalização;
        * espessura fisicamente plausível;
        * auto-interseção entre extradorso e intradorso.

        Args:
            repair: Se ``True``, aplica correções automáticas quando possível.

        Returns:
            :class:`ValidationReport`.
        """
        report = ValidationReport()

        if not np.all(np.isfinite(self.coords)):
            n_bad = int((~np.isfinite(self.coords)).any(axis=1).sum())
            if repair:
                mask = np.isfinite(self.coords).all(axis=1)
                self.coords = self.coords[mask]
                self._cache.clear()
                report.repairs.append(f"{n_bad} ponto(s) NaN/inf removido(s)")
            else:
                report.add_issue(f"{n_bad} ponto(s) com NaN/inf")

        if self.n_points < MIN_POINTS:
            report.add_issue(
                f"apenas {self.n_points} pontos (mínimo {MIN_POINTS})"
            )
            return report

        n_dup = self.remove_duplicates() if repair else 0
        if n_dup:
            report.repairs.append(f"{n_dup} ponto(s) duplicado(s) removido(s)")

        try:
            self.normalize()
            report.repairs.append("normalizado para corda unitária")
        except GeometryError as exc:
            report.add_issue(str(exc))
            return report

        if repair and self.close_trailing_edge():
            report.repairs.append("bordo de fuga fechado")

        x = self.x
        if x.min() < -1e-6 or x.max() > 1.0 + 1e-6:
            report.warnings.append(
                f"x fora de [0, 1] após normalização ({x.min():.4f}, {x.max():.4f})"
            )
        if np.abs(self.y).max() > 0.5:
            report.add_issue("|y| > 0.5c: coordenadas implausíveis")

        thickness = self.max_thickness()
        if thickness < 0.01:
            report.add_issue(f"espessura máxima {thickness:.4f}c é implausível")
        elif thickness > 0.40:
            report.add_issue(f"espessura máxima {thickness:.4f}c é implausível")

        if self.has_self_intersection():
            report.add_issue("extradorso e intradorso se cruzam (auto-interseção)")

        if self.n_points < 60:
            report.warnings.append(
                f"{self.n_points} pontos: resolução baixa; o XFOIL fará repanel"
            )
        return report

    def has_self_intersection(self, tol: float = 1e-6) -> bool:
        """Detecta cruzamento entre extradorso e intradorso.

        Compara as superfícies em uma malha comum de ``x``; se o intradorso
        ultrapassa o extradorso em qualquer estação (fora do bordo de ataque e
        do bordo de fuga), a geometria é inválida.
        """
        upper, lower = self.surfaces()
        if len(upper) < 3 or len(lower) < 3:
            return True
        xs = np.linspace(0.005, 0.995, 200)
        try:
            yu = _interp_surface(upper, xs)
            yl = _interp_surface(lower, xs)
        except GeometryError:
            return True
        return bool(np.any(yl - yu > tol))

    # ------------------------------------------------------------------ #
    # Caracterização geométrica
    # ------------------------------------------------------------------ #
    def thickness_distribution(
        self, n: int = 200
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distribuições de espessura e linha de curvatura média.

        Args:
            n: Número de estações de ``x``.

        Returns:
            Tupla ``(x, thickness, camber)``.
        """
        key = ("dist", n)
        if key in self._cache:
            return self._cache[key]
        upper, lower = self.surfaces()
        xs = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n)))
        yu = _interp_surface(upper, xs)
        yl = _interp_surface(lower, xs)
        result = (xs, yu - yl, 0.5 * (yu + yl))
        self._cache[key] = result
        return result

    def max_thickness(self) -> float:
        """Espessura máxima em fração da corda."""
        _, t, _ = self.thickness_distribution()
        return float(np.max(t))

    def max_thickness_position(self) -> float:
        """Posição ``x/c`` da espessura máxima."""
        xs, t, _ = self.thickness_distribution()
        return float(xs[int(np.argmax(t))])

    def zero_lift_angle(self) -> float:
        r"""Ângulo de sustentação nula pela teoria de perfil fino [graus].

        .. math::
            \alpha_{L0} = -\frac{1}{\pi}\int_0^{\pi}
            \frac{\mathrm{d}z}{\mathrm{d}x}\,(\cos\theta - 1)\,
            \mathrm{d}\theta

        Serve para dar ao método de vórtices aquilo que ele sozinho não tem: a
        **curvatura** do perfil. Uma malha de painéis planos não sabe que a
        seção sustenta a ângulo de ataque nulo, e por isso subestima o CL de
        qualquer asa cambada — numa asa voadora de perfil refletido isso deu
        24 % de erro em CL num caso real.

        O valor geométrico é a estimativa de recurso: quando há polar do
        XFOIL, o ângulo medido nela é melhor, porque inclui o efeito da camada
        limite, que reduz a curvatura efetiva perto do bordo de fuga.
        """
        cached = self._cache.get("alpha_l0")
        if cached is not None:
            return float(cached)

        xs, _, camber = self.thickness_distribution()
        interior = (xs > 1e-6) & (xs < 1.0 - 1e-6)
        if np.count_nonzero(interior) < 8:
            return 0.0
        x = xs[interior]
        slope = np.gradient(camber[interior], x)
        theta = np.arccos(np.clip(1.0 - 2.0 * x, -1.0, 1.0))
        value = math.degrees(
            -float(np.trapezoid(slope * (np.cos(theta) - 1.0), theta)) / math.pi
        )
        self._cache["alpha_l0"] = value
        return value

    def max_camber(self) -> float:
        """Curvatura máxima (valor com sinal, pelo maior módulo)."""
        _, _, camber = self.thickness_distribution()
        return float(camber[int(np.argmax(np.abs(camber)))])

    def max_camber_position(self) -> float:
        """Posição ``x/c`` da curvatura máxima em módulo."""
        xs, _, camber = self.thickness_distribution()
        return float(xs[int(np.argmax(np.abs(camber)))])

    def leading_edge_radius(self) -> float:
        """Raio do bordo de ataque, estimado por ajuste circular.

        Ajusta um círculo por mínimos quadrados aos pontos com ``x < 0.02c``,
        o que é numericamente mais estável do que diferenciar a superfície.

        Returns:
            Raio em fração da corda; ``0.0`` se o ajuste falhar.
        """
        mask = self.x < 0.02
        pts = self.coords[mask]
        if len(pts) < 4:
            return 0.0
        # Ajuste algébrico: x² + y² + D·x + E·y + F = 0  ->  r = sqrt((D²+E²)/4 - F)
        a = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
        b = -(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        try:
            sol, *_ = np.linalg.lstsq(a, b, rcond=None)
        except np.linalg.LinAlgError:
            return 0.0
        d, e, f = sol
        disc = (d**2 + e**2) / 4.0 - f
        return float(math.sqrt(disc)) if disc > 0 else 0.0

    def trailing_edge_thickness(self) -> float:
        """Espessura do bordo de fuga em fração da corda."""
        return float(abs(self.coords[0, 1] - self.coords[-1, 1]))

    def area(self) -> float:
        """Área da seção (fração de ``c²``), pela fórmula do shoelace."""
        x, y = self.x, self.y
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def shape_distance(self, other: "Airfoil", n: int = 120) -> float:
        """Maior discrepância geométrica entre dois perfis, em frações da corda.

        Compara as distribuições de espessura e de curvatura numa malha cosseno
        comum, o que torna a medida independente do número de pontos, da
        distribuição e do formato do arquivo de origem.

        Args:
            other: Perfil a comparar.
            n: Número de estações da malha de comparação.

        Returns:
            Desvio máximo em ``c``. Zero significa geometrias idênticas.
        """
        _, t_a, c_a = self.thickness_distribution(n)
        _, t_b, c_b = other.thickness_distribution(n)
        return float(
            max(np.max(np.abs(t_a - t_b)), np.max(np.abs(c_a - c_b)))
        )

    def geometric_summary(self) -> dict:
        """Resumo dos descritores geométricos principais."""
        return {
            "n_points": self.n_points,
            "max_thickness": self.max_thickness(),
            "max_thickness_pos": self.max_thickness_position(),
            "max_camber": self.max_camber(),
            "max_camber_pos": self.max_camber_position(),
            "le_radius": self.leading_edge_radius(),
            "te_thickness": self.trailing_edge_thickness(),
            "area": self.area(),
        }

    # ------------------------------------------------------------------ #
    # Reamostragem e escrita
    # ------------------------------------------------------------------ #
    def resample(self, n_per_surface: int = 120) -> "Airfoil":
        """Reamostra com distribuição cosseno (refina bordo de ataque e fuga).

        Args:
            n_per_surface: Pontos por superfície.

        Returns:
            Novo :class:`Airfoil` reamostrado.
        """
        upper, lower = self.surfaces()
        xs = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_per_surface)))
        yu = _interp_surface(upper, xs)
        yl = _interp_surface(lower, xs)
        coords = np.vstack(
            [
                np.column_stack([xs, yu])[::-1],
                np.column_stack([xs, yl])[1:],
            ]
        )
        return Airfoil(self.name, coords, self.source)

    def to_dat(self, path: Path | str, header: Optional[str] = None) -> Path:
        """Grava o perfil em formato Selig ``.dat``.

        Args:
            path: Caminho de destino.
            header: Cabeçalho; usa ``self.name`` se omitido.

        Returns:
            O caminho escrito.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [header or self.name]
        lines += [f"{px:> 12.8f}  {py:> 12.8f}" for px, py in self.coords]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def __repr__(self) -> str:  # pragma: no cover - conveniência
        return (
            f"Airfoil(name={self.name!r}, n={self.n_points}, "
            f"t={self.max_thickness():.4f}, camber={self.max_camber():+.4f})"
        )


# --------------------------------------------------------------------------- #
# Funções auxiliares de parsing
# --------------------------------------------------------------------------- #


def _parse_dat_lines(
    lines: Iterable[str], fallback_name: str
) -> Tuple[str, List[Tuple[float, float]]]:
    """Extrai nome e pontos de um arquivo ``.dat`` (Selig ou Lednicer)."""
    name = ""
    numeric: List[Tuple[float, float]] = []
    header_counts: Optional[Tuple[float, float]] = None

    for idx, raw in enumerate(lines):
        line = raw.strip().replace(",", " ")
        if not line:
            continue
        parts = line.split()
        try:
            values = [float(p) for p in parts[:2]]
        except ValueError:
            if idx == 0 or not name:
                name = line
            continue
        if len(values) < 2:
            continue
        # Cabeçalho Lednicer: dois inteiros > 1 (contagens de pontos).
        if not numeric and values[0] > 1.5 and values[1] > 1.5:
            header_counts = (values[0], values[1])
            continue
        numeric.append((values[0], values[1]))

    if header_counts is not None:
        n_up, n_lo = int(round(header_counts[0])), int(round(header_counts[1]))
        if n_up + n_lo <= len(numeric):
            upper = numeric[:n_up]
            lower = numeric[n_up : n_up + n_lo]
            selig = list(reversed(upper)) + lower[1:]
            return name or fallback_name, selig

    return name or fallback_name, numeric


def _ensure_selig_order(coords: np.ndarray) -> np.ndarray:
    """Garante a ordem Selig (TE -> extradorso -> LE -> intradorso -> TE).

    Detecta o formato Lednicer não sinalizado (x monotonicamente crescente em
    duas metades) e converte; caso a sequência esteja invertida (começa no
    bordo de ataque), reverte a orientação para que o extradorso venha primeiro.
    """
    if len(coords) < 5:
        return coords

    x = coords[:, 0]
    i_le = int(np.argmin(x))

    # Formato Lednicer implícito: começa e termina no bordo de ataque em x=0
    # com dois ramos crescentes.
    if i_le in (0, len(coords) - 1):
        # Procura o ponto onde x volta a diminuir (fim do primeiro ramo).
        drops = np.where(np.diff(x) < 0)[0]
        if len(drops) == 1:
            split = int(drops[0]) + 1
            first = coords[:split]
            second = coords[split:]
            if first[-1, 1] >= second[-1, 1]:
                upper, lower = first, second
            else:
                upper, lower = second, first
            return np.vstack([upper[::-1], lower])
        return coords

    # Ordem Selig: garante que o primeiro ramo (TE->LE) é o extradorso.
    upper_mean = float(np.mean(coords[:i_le, 1])) if i_le > 0 else 0.0
    lower_mean = float(np.mean(coords[i_le + 1 :, 1])) if i_le < len(coords) - 1 else 0.0
    if upper_mean < lower_mean:
        return coords[::-1]
    return coords


def _find_duplicate(
    candidate: Airfoil, existing: Sequence[Airfoil], tolerance: float
) -> Optional[str]:
    """Procura, entre os perfis já carregados, um geometricamente idêntico.

    Um pré-filtro barato por espessura e curvatura máximas evita a comparação
    completa na maioria dos pares, mantendo o custo praticamente linear mesmo
    com centenas de perfis.

    Args:
        candidate: Perfil recém-carregado.
        existing: Perfis já aceitos.
        tolerance: Desvio máximo tolerado.

    Returns:
        Nome do perfil equivalente, ou ``None`` se for uma geometria nova.
    """
    thickness = candidate.max_thickness()
    camber = candidate.max_camber()
    for other in existing:
        if abs(other.max_thickness() - thickness) > tolerance:
            continue
        if abs(other.max_camber() - camber) > tolerance:
            continue
        if candidate.shape_distance(other) <= tolerance:
            return other.name
    return None


def _interp_surface(surface: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Interpola ``y(x)`` sobre uma superfície ordenada do BA para o BF.

    Args:
        surface: Array ``(N, 2)`` com ``x`` não decrescente.
        xs: Estações de interpolação.

    Returns:
        Valores de ``y`` interpolados.

    Raises:
        GeometryError: Se a superfície tiver pontos insuficientes.
    """
    if len(surface) < 2:
        raise GeometryError("superfície com pontos insuficientes para interpolar")
    sx, sy = surface[:, 0], surface[:, 1]
    order = np.argsort(sx, kind="stable")
    sx, sy = sx[order], sy[order]
    # np.interp exige x estritamente crescente: agrega duplicatas pela média.
    unique_x, inverse = np.unique(sx, return_inverse=True)
    if len(unique_x) < len(sx):
        sums = np.zeros(len(unique_x))
        counts = np.zeros(len(unique_x))
        np.add.at(sums, inverse, sy)
        np.add.at(counts, inverse, 1.0)
        sy = sums / counts
        sx = unique_x
    return np.interp(xs, sx, sy)


def load_airfoil_folder(
    folder: Path | str,
    patterns: Sequence[str] = ("*.dat", "*.txt", "*.csv"),
    repair: bool = True,
    deduplicate: bool = True,
    duplicate_tolerance: float = DUPLICATE_SHAPE_TOL,
    exclude: Sequence[Path | str] = (),
) -> Tuple[List[Airfoil], List[Tuple[str, str]]]:
    """Carrega e valida todos os perfis de uma pasta.

    Geometrias repetidas são carregadas **uma única vez**. A comparação é feita
    pela forma (:meth:`Airfoil.shape_distance`), e não pelo nome do arquivo: o
    mesmo perfil salvo com nomes diferentes, em formatos diferentes (Selig e
    Lednicer) ou com pequenas diferenças de arredondamento é reconhecido como
    duplicata.

    Isso importa para a decisão: duas cópias da mesma geometria ocupariam duas
    vagas do ranking e distorceriam a normalização do TOPSIS, que trata cada
    linha da matriz como uma alternativa independente.

    Args:
        folder: Diretório de entrada.
        patterns: Padrões de arquivo aceitos.
        repair: Aplica reparo automático.
        deduplicate: Ignora geometrias repetidas.
        duplicate_tolerance: Desvio máximo, em frações da corda, abaixo do qual
            duas geometrias são consideradas a mesma.
        exclude: Arquivos a ignorar (por exemplo, polares prontas que dividem
            a pasta com as geometrias).

    Returns:
        Tupla ``(perfis_válidos, ocorrências)``, onde ``ocorrências`` é uma
        lista de ``(nome_do_arquivo, motivo)`` com falhas de leitura, rejeições
        e duplicatas ignoradas.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise GeometryError(f"Pasta de perfis não encontrada: {folder}")

    skip = {Path(p).name.lower() for p in exclude}
    files: List[Path] = []
    for pattern in patterns:
        files.extend(p for p in sorted(folder.glob(pattern)) if p.name.lower() not in skip)

    airfoils: List[Airfoil] = []
    failures: List[Tuple[str, str]] = []
    seen_names: set[str] = set()

    for path in files:
        try:
            foil = Airfoil.from_file(path)
        except (GeometryError, OSError, ValueError) as exc:
            failures.append((path.name, f"leitura falhou: {exc}"))
            logger.error("Falha ao ler %s: %s", path.name, exc)
            continue

        report = foil.validate(repair=repair)
        if not report.valid:
            failures.append((path.name, report.summary()))
            logger.error("Geometria inválida em %s: %s", path.name, report.summary())
            continue

        if deduplicate:
            original = _find_duplicate(foil, airfoils, duplicate_tolerance)
            if original is not None:
                failures.append(
                    (path.name, f"duplicata geométrica de '{original}' — ignorado")
                )
                logger.info(
                    "%s ignorado: geometria idêntica à de '%s'.", path.name, original
                )
                continue

        if foil.name in seen_names:
            foil.name = f"{foil.name}_{path.stem}"
        seen_names.add(foil.name)

        if report.repairs or report.warnings:
            logger.info("%s carregado (%s).", foil.name, report.summary())
        else:
            logger.info("%s carregado.", foil.name)
        airfoils.append(foil)

    return airfoils, failures
