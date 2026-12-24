r"""Arrasto parasita por componentes (*build-up*).

O que não é asa nem empenagem (fuselagem, trem, rodas, motor exposto,
frestas) entra como área equivalente de arrasto :math:`C_D A` [m²]. A soma,
dividida pela área alar, é o :math:`C_{D0}` parasita que se soma ao arrasto
induzido (VLM) e ao de perfil (XFOIL, faixa a faixa) na polar 3D.

Fuselagem e carenagens (corpos alinhados), Raymer (*Aircraft Design*, 6ª ed.,
§12.5):

.. math::
   C_D A = C_f \cdot FF \cdot Q \cdot S_{wet},\qquad
   FF = 1 + \frac{60}{f^3} + \frac{f}{400},\quad f = l/d

com :math:`C_f` de placa plana misto: laminar (Blasius,
:math:`1{,}328/\sqrt{Re}`) até a transição e turbulento (Schlichting,
:math:`0{,}455/(\log_{10} Re)^{2{,}58}`) depois (correção de Prandtl), e o
Reynolds turbulento limitado pelo de corte da rugosidade
:math:`Re_{corte} = 38{,}21\,(l/k)^{1{,}053}`.

Corpos rombudos, coeficiente sobre a área frontal (Hoerner, *Fluid-Dynamic
Drag*, cap. 3 e 13), com Reynolds subcrítico típico do AeroDesign:

* roda com pneu, exposta: 0,25 (diâmetro × largura);
* perna de trem (lâmina ou arame) e cilindro transversal: 1,2 e 1,1;
* placa normal ao escoamento: 1,17.

Interferência e protuberâncias não listadas entram como porcentagem sobre a
soma. Asas, empenagens e winglets **não** entram aqui: o arrasto de perfil
deles já sai das polares do XFOIL em cada faixa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

#: Coeficientes típicos sobre a área frontal (Hoerner).
TYPICAL_CD = {"roda": 0.25, "perna": 1.2, "cilindro": 1.1, "placa": 1.17}
KIND_LABEL = {"roda": "roda", "perna": "perna de trem", "cilindro": "cilindro transversal",
              "carenagem": "corpo carenado", "placa": "placa normal", "livre": "área de arrasto informada"}


def cf_laminar(re: float) -> float:
    return 1.328 / math.sqrt(max(re, 1.0))


def cf_turbulent(re: float) -> float:
    return 0.455 / math.log10(max(re, 10.0)) ** 2.58


def cf_mixed(re: float, transition: float = 0.0, length: float = 1.0, roughness_m: float = 0.0) -> float:
    """Atrito médio de placa plana com trecho laminar inicial e rugosidade."""
    re = max(re, 1.0)
    re_t = re
    if roughness_m > 0 and length > 0:
        re_t = min(re, 38.21 * (length / roughness_m) ** 1.053)
    x = min(max(transition, 0.0), 1.0)
    if x >= 1.0:
        return cf_laminar(re)
    cf = cf_turbulent(re_t)
    if x > 0:
        re_x = max(x * re, 1.0)
        cf -= x * (cf_turbulent(re_x) - cf_laminar(re_x))
    return float(max(cf, cf_laminar(re)))


def body_form_factor(fineness: float) -> float:
    f = max(fineness, 1.0)
    return 1.0 + 60.0 / f ** 3 + f / 400.0


@dataclass
class DragComponent:
    """Uma parcela do arrasto parasita."""

    name: str
    kind: str
    cd_area: float                  # C_D·A [m²]
    cd0: float                      # referido à área alar
    detail: Dict[str, float] = field(default_factory=dict)

    def to_row(self) -> dict:
        row = {"componente": self.name, "tipo": KIND_LABEL.get(self.kind, self.kind),
               "CD·A [cm²]": 1e4 * self.cd_area, "CD0 (ref. S)": self.cd0}
        row.update(self.detail)
        return row


@dataclass
class DragBuildup:
    """Arrasto parasita total e por componente, numa velocidade."""

    speed: float
    reference_area: float
    components: List[DragComponent] = field(default_factory=list)
    interference_pct: float = 0.0
    protuberance_pct: float = 0.0

    @property
    def subtotal(self) -> float:
        return sum(c.cd0 for c in self.components)

    @property
    def interference(self) -> float:
        return self.subtotal * self.interference_pct / 100.0

    @property
    def protuberance(self) -> float:
        return self.subtotal * self.protuberance_pct / 100.0

    @property
    def total(self) -> float:
        return self.subtotal + self.interference + self.protuberance

    def rows(self) -> List[dict]:
        rows = [c.to_row() for c in self.components]
        s = self.reference_area
        for name, value in (("interferência e frestas", self.interference),
                            ("protuberâncias não listadas", self.protuberance)):
            rows.append({"componente": name, "tipo": "porcentagem",
                         "CD·A [cm²]": 1e4 * value * s, "CD0 (ref. S)": value})
        rows.append({"componente": "TOTAL parasita", "tipo": "", "CD·A [cm²]": 1e4 * self.total * s,
                     "CD0 (ref. S)": self.total})
        return rows

    def grouped(self) -> Dict[str, float]:
        """CD0 por grupo (fuselagem, trem, outros, interferência)."""
        out: Dict[str, float] = {}
        for c in self.components:
            key = ("fuselagem" if c.kind == "fuselagem" else
                   "trem de pouso" if c.kind in ("roda", "perna") else c.name)
            out[key] = out.get(key, 0.0) + c.cd0
        out["interferência e protuberâncias"] = self.interference + self.protuberance
        return out


def _item(raw):
    from core.config import DragItemConfig

    if isinstance(raw, DragItemConfig):
        return raw
    if isinstance(raw, dict):
        return DragItemConfig(**{k: v for k, v in raw.items() if k in DragItemConfig.__dataclass_fields__})
    return raw


def parasite_buildup(aircraft, cfg, speed: float, kinematic_viscosity: float = 1.5e-5,
                     items: Optional[Sequence] = None) -> DragBuildup:
    """Monta o arrasto parasita da aeronave na velocidade ``speed``.

    Args:
        aircraft: :class:`~aircraft.geometry.Aircraft` (fuselagem e área alar).
        cfg: :class:`~core.config.DragConfig`.
        speed: Velocidade [m/s].
        kinematic_viscosity: ν [m²/s].
        items: Componentes; padrão ``cfg.items``.
    """
    s_ref = float(aircraft.reference_area)
    out = DragBuildup(speed=float(speed), reference_area=s_ref,
                      interference_pct=float(cfg.interference_pct),
                      protuberance_pct=float(cfg.protuberance_pct))
    nu = max(kinematic_viscosity, 1e-9)
    k = float(cfg.roughness_um) * 1e-6
    fus = getattr(aircraft, "fuselage", None)
    if not getattr(cfg, "include_fuselage", True):
        fus = None
    if fus is not None and fus.length > 0 and fus.max_width > 0:
        re = speed * fus.length / nu
        cf = cf_mixed(re, cfg.transition, fus.length, k)
        fine = fus.length / fus.max_width
        ff = body_form_factor(fine)
        swet = fus.effective_wetted_area()
        cda = cf * ff * cfg.fuselage_interference * swet
        out.components.append(DragComponent(
            "fuselagem", "fuselagem", cda, cda / s_ref,
            {"Re": re, "Cf": cf, "FF": ff, "Swet [m²]": swet, "l/d": fine}))
    for raw in (items if items is not None else cfg.items):
        it = _item(raw)
        n = max(int(it.count), 0)
        if n == 0:
            continue
        a, b = float(it.a_m), float(it.b_m)
        detail: Dict[str, float] = {}
        if it.kind == "livre":
            cda1 = float(it.cd_area_m2)
        elif it.kind == "carenagem":
            if a <= 0 or b <= 0:
                continue
            re = speed * a / nu
            cf = cf_mixed(re, cfg.transition, a, k)
            ff = body_form_factor(a / b)
            swet = math.pi * b * a * 0.8
            cd_front = it.cd if it.cd > 0 else cf * ff * swet / (math.pi * b * b / 4.0)
            cda1 = cd_front * math.pi * b * b / 4.0
            detail = {"Re": re, "Cf": cf, "FF": ff, "CD frontal": cd_front}
        else:
            if a <= 0 or b <= 0:
                continue
            area = a * b
            cd = it.cd if it.cd > 0 else TYPICAL_CD.get(it.kind, 1.0)
            cda1 = cd * area
            detail = {"área frontal [cm²]": 1e4 * area, "CD frontal": cd}
        cda = cda1 * n
        out.components.append(DragComponent(f"{it.name}" + (f" (×{n})" if n > 1 else ""), it.kind,
                                            cda, cda / s_ref, detail))
    return out


def legacy_parasite(aircraft, include_fuselage: bool = True) -> float:
    """O arrasto parasita antigo (fuselagem por atrito + ``extra_cd0``); zero se excluído."""
    fus = getattr(aircraft, "fuselage", None)
    if fus is None or not include_fuselage:
        return 0.0
    return fus.parasite_cd(aircraft.reference_area)


def parasite_for_analysis(aircraft, performance, speed: Optional[float] = None,
                          kinematic_viscosity: Optional[float] = None) -> float:
    """CD0 parasita que a polar 3D deve usar (build-up se ligado)."""
    cfg = getattr(performance, "drag", None)
    if cfg is None or not cfg.enabled:
        return legacy_parasite(aircraft, getattr(cfg, "include_fuselage", True)) + getattr(cfg, "flight_cd0", 0.0)
    settings = performance.analysis3d
    v = float(speed if speed is not None else settings.velocity_ms)
    nu = float(kinematic_viscosity if kinematic_viscosity is not None else settings.kinematic_viscosity)
    return parasite_buildup(aircraft, cfg, v, nu).total + getattr(cfg, "flight_cd0", 0.0)
