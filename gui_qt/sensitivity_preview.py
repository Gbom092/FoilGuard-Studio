"""Desenho das imperfeições sobre o perfil, ao vivo com o formulário.

Antes de rodar, gera as geometrias deformadas com a configuração da tela (as
mesmas funções de ``construction`` que a análise usa, sem XFOIL) e desenha onde
cada imperfeição fica. Escolhendo uma imperfeição, aparecem todos os níveis
dela, ampliados para ficarem visíveis. Depois de rodar, as caixas trazem também
o que cada uma causou.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

FAMILIES = ("roughness", "waviness", "leading_edge", "trailing_gap", "thickness", "camber", "step")
LABELS = {
    "all": "Todas (nível mais forte)", "roughness": "Rugosidade", "waviness": "Abaulamento entre nervuras",
    "leading_edge": "Bordo de ataque", "trailing_gap": "Folga no bordo de fuga", "thickness": "Espessura",
    "camber": "Arqueamento", "step": "Degrau/junta", "chordwise": "Mapa ao longo da corda",
    "combined": "Todos combinados",
}
SHORT = {"roughness": "Rugosidade", "waviness": "Ondulação", "leading_edge": "Bordo de ataque",
         "trailing_gap": "Folga no bordo de fuga", "thickness": "Espessura", "camber": "Arqueamento",
         "step": "Degrau/junta", "chordwise": "Calombo na corda", "combined": "Todos combinados"}
COLORS = {"roughness": "#0072B2", "waviness": "#D55E00", "leading_edge": "#009E73", "trailing_gap": "#CC79A7",
          "thickness": "#E69F00", "camber": "#56B4E9", "step": "#AA4499", "chordwise": "#44AA99",
          "combined": "#DDCC77"}
#: Caixa de cada família (fração do eixo), como no gráfico do relatório.
BOXES = {"leading_edge": (0.0, 0.985), "step": (0.25, 0.985), "waviness": (0.51, 0.985),
         "trailing_gap": (0.77, 0.985), "roughness": (0.0, 0.25), "thickness": (0.36, 0.25),
         "camber": (0.72, 0.25)}
SIGNED = ("thickness", "camber", "step")


@dataclass
class PreviewData:
    airfoil: Any = None
    profile: str = ""
    #: família -> casos (do mais leve ao mais forte em intensidade)
    cases: Dict[str, List[Any]] = field(default_factory=dict)
    #: configuração de construção usada (para os textos)
    config: Any = None
    focus: str = "all"
    palette: Any = None
    #: resultado da análise do mesmo perfil (efeitos nas caixas), se houver
    result: Any = None
    message: str = ""
    #: Imperfeição recém-ligada em "Todas": destacada por um instante.
    highlight: str = ""


def build_cases(airfoil, construction) -> Dict[str, List[Any]]:
    """Casos por família, sem Monte Carlo (um por nível) e sem XFOIL."""
    from construction.simulator import defect_intensity, generate_chordwise_cases, generate_defect_cases

    import copy as _copy

    cfg = _copy.deepcopy(construction)
    try:
        cfg.monte_carlo.enabled = False
    except AttributeError:
        pass
    out: Dict[str, List[Any]] = {}
    for case in generate_defect_cases(airfoil, cfg):
        if case.family == "baseline":
            continue
        out.setdefault(case.family, []).append(case)
    for fam, items in out.items():
        items.sort(key=lambda c: abs(defect_intensity(c)) if np.isfinite(defect_intensity(c)) else 0.0)
    if getattr(cfg.chordwise, "enabled", False):
        out["chordwise"] = list(generate_chordwise_cases(airfoil, cfg))
    return out


def _signed(case) -> float:
    from construction.simulator import defect_intensity, signed_intensity

    v = signed_intensity(case)
    return float(v) if np.isfinite(v) else float(defect_intensity(case))


def _level_text(case) -> str:
    if case.family == "combined":
        return "(nível máx. de cada)"
    v = _signed(case)
    if not np.isfinite(v):
        return ""
    return f"{100 * v:+.2g}% c" if case.family in SIGNED else f"{100 * abs(v):.2g}% c"


def _config_lines(fam: str, cfg) -> List[str]:
    """O que foi configurado (antes de rodar)."""
    if cfg is None:
        return []
    pct = lambda vs: " · ".join(f"{100 * v:.2g}" for v in vs)  # noqa: E731
    try:
        if fam == "roughness":
            r = cfg.roughness
            return [f"k de {100 * r.k_min:.2g} a {100 * r.k_max:.2g}% c, {r.n_levels} níveis",
                    "transição antecipada" if r.force_transition else "só ruído geométrico"]
        if fam == "waviness":
            w = cfg.waviness
            lines = [f"amplitudes {pct(w.amplitudes)}% c", f"entre {100 * w.le_sheeting_end:.0f}% e "
                     f"{100 * w.te_sheeting_start:.0f}% da corda"]
            if w.chord_mm and w.rib_spacing_mm:
                from construction.waviness import bay_count

                lines.append(f"{bay_count(w)} vãos de nervura")
            lines.append(f"fator extra {w.upper_surface_factor:g} · intra {w.lower_surface_factor:g}")
            return lines
        if fam == "leading_edge":
            le = cfg.leading_edge
            kind = "protuberância" if le.sign >= 0 else "amassado"
            surf = {"upper": "extradorso", "lower": "intradorso", "both": "os dois lados"}.get(le.surface, le.surface)
            return [f"{kind}, {pct(le.amplitudes)}% c", f"em x/c = {le.position:g}, largura {le.width:g}", surf]
        if fam == "trailing_gap":
            tg = cfg.trailing_gap
            return [f"aberturas {pct(tg.gaps)}% c", f"rampa de {100 * tg.ramp_length:.0f}% da corda"]
        if fam == "thickness":
            return [f"Δt {pct(cfg.thickness.deltas)}% c"]
        if fam == "camber":
            return [f"Δf {pct(cfg.camber.deltas)}% c"]
        if fam == "step":
            st = cfg.step
            return [f"alturas {pct(st.heights)}% c", f"de x/c {st.position:g} a {st.position + st.length:g}"]
        if fam == "chordwise":
            cw = cfg.chordwise
            return [f"{cw.n_positions} posições, calombo de {100 * cw.amplitude:.2g}% c"]
    except Exception:  # noqa: BLE001 - texto é só apoio
        return []
    return []


def _effect_lines(d: PreviewData, fam: str) -> List[str]:
    """Efeito no nível mais forte, do resultado da análise (se houver)."""
    res = d.result
    if res is None:
        return []
    from construction.simulator import defect_intensity
    from plots.sensitivity_plots import _effect_lines as lines

    groups: Dict[str, list] = {}
    for o in res.outcomes:
        if o.ok and o.case.family == fam:
            groups.setdefault(o.case.base_label or o.case.label, []).append(o)
    if not groups:
        return []
    _label, outs = max(groups.items(), key=lambda kv: defect_intensity(kv[1][0].case))
    try:
        return lines(outs, res.baseline_metrics)
    except Exception:  # noqa: BLE001
        return []


def _compact_effects(d: PreviewData, fam: str) -> str:
    """Uma linha curta com o efeito do nível mais forte: CLmax, CD e estol."""
    res = d.result
    if res is None:
        return ""
    from construction.simulator import defect_intensity

    groups: Dict[str, list] = {}
    for o in res.outcomes:
        if o.ok and o.case.family == fam:
            groups.setdefault(o.case.base_label or o.case.label, []).append(o)
    if not groups:
        return ""
    _l, outs = max(groups.items(), key=lambda kv: defect_intensity(kv[1][0].case))
    base = res.baseline_metrics

    def mean(key):
        v = np.array([o.deltas.get(key, np.nan) for o in outs], float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else np.nan

    parts = []
    for key, name in (("CLmax", "CLmax"), ("CDref", "CD")):
        dv, b = mean(key), base.get(key, np.nan)
        if np.isfinite(dv) and np.isfinite(b) and b:
            parts.append(f"{name} {100 * dv / abs(b):+.1f}%")
    st = mean("alpha_stall")
    if np.isfinite(st):
        parts.append(f"estol {st:+.1f}°")
    return " · ".join(parts)


def _surfaces(xy: np.ndarray):
    i = int(np.argmin(xy[:, 0]))
    return xy[: i + 1], xy[i:], i


def plot_defects(fig, d: PreviewData) -> None:
    from matplotlib.lines import Line2D

    p = d.palette
    card = getattr(p, "card", "white")
    text = getattr(p, "text", "#222222")
    muted = getattr(p, "muted", "#888888")
    focus = d.focus
    single = focus != "all"
    w_px = fig.get_size_inches()[0] * fig.dpi
    # Painel estreito: em vez das caixas espalhadas (que se sobrepõem), números
    # sobre o perfil e a lista ao lado. Janela larga: caixas como no relatório.
    compact = (not single) and w_px < 1100 and d.airfoil is not None
    if compact:
        fig.set_layout_engine("none")
        ax = fig.add_axes([0.075, 0.13, 0.46, 0.72] if d.result is not None else [0.075, 0.13, 0.53, 0.72])
    else:
        ax = fig.add_subplot(111)
    if d.airfoil is None:
        ax.set_axis_off()
        ax.text(0.5, 0.5, d.message or "Escolha uma pasta com perfis para ver as imperfeições.", ha="center",
                va="center", color=muted, transform=ax.transAxes)
        return
    xy0 = np.asarray(d.airfoil.coords, float)
    ax.fill(xy0[:, 0], xy0[:, 1], color=muted, alpha=0.28, zorder=1, lw=0)
    ax.plot(xy0[:, 0], xy0[:, 1], color=muted, lw=1.0, zorder=2)
    upper, lower, i_le = _surfaces(xy0)

    fams = [f for f in FAMILIES if d.cases.get(f)] if focus == "all" else [focus]
    handles: List[Any] = []
    items: List[tuple] = []

    for fam in fams:
        cases = d.cases.get(fam) or []
        col = COLORS.get(fam, text)
        if not cases:
            if single:
                ax.text(0.5, 0.86, f"{LABELS.get(fam, fam)}: desligada ou sem níveis. Marque a opção no "
                        "formulário para ver aqui.", ha="center", va="center", color=muted,
                        transform=ax.transAxes, fontsize=9)
            continue
        strongest = cases[-1]
        dy_max = 0.0
        for c in cases:
            xy = np.asarray(c.airfoil.coords, float)
            if xy.shape == xy0.shape:
                dy_max = max(dy_max, float(np.max(np.abs(xy[:, 1] - xy0[:, 1]))))
        global_shape = fam in ("thickness", "camber", "combined")
        if fam in ("roughness",):
            factor = 1.0
        elif global_shape:
            factor = float(np.clip(0.015 / dy_max, 1.0, 20.0)) if dy_max > 1e-9 else 1.0
        else:
            factor = float(np.clip(0.035 / dy_max, 1.0, 400.0)) if dy_max > 1e-9 else 1.0
        shown_cases = cases if single else [strongest]
        anchor = None
        for k, c in enumerate(shown_cases):
            alpha = 1.0 if (not single or len(shown_cases) == 1) else 0.35 + 0.65 * (k + 1) / len(shown_cases)
            lw = 2.2 if c is strongest else 1.4
            if not single and d.highlight:
                # Recém-ligada em destaque; as outras recuam um pouco.
                if fam == d.highlight:
                    lw = 3.4
                else:
                    alpha *= 0.4
            xy = np.asarray(c.airfoil.coords, float)
            if fam == "roughness":
                ax.plot(xy0[:, 0], xy0[:, 1], color=col, lw=3 + 3 * alpha, alpha=0.18 + 0.25 * alpha, zorder=3)
                for xtr, part, sgn in ((c.xtr_top, upper, 1), (c.xtr_bottom, lower, -1)):
                    if xtr is None or not np.isfinite(xtr) or xtr >= 0.999:
                        continue
                    o = np.argsort(part[:, 0])
                    ytr = float(np.interp(xtr, part[o, 0], part[o, 1]))
                    ax.plot([xtr], [ytr], marker="|", ms=16, mew=2.4, color=col, alpha=alpha, zorder=5)
                    if c is strongest and not compact:
                        ax.annotate(f"transição {xtr:.2f}c", (xtr, ytr), xytext=(0, 12 * sgn - (8 if sgn < 0 else 0)),
                                    textcoords="offset points", ha="center", fontsize=7, color=col)
                o = np.argsort(lower[:, 0])
                anchor = (0.5, float(np.interp(0.5, lower[o, 0], lower[o, 1])))
                if single:
                    handles.append(Line2D([], [], color=col, lw=4, alpha=alpha, label=f"k = {_level_text(c)}"))
                continue
            if fam == "chordwise":
                if xy.shape != xy0.shape:
                    continue
                dy = xy[:, 1] - xy0[:, 1]
                kk = int(np.argmax(np.abs(dy)))
                ax.plot([xy0[kk, 0]], [xy0[kk, 1]], marker="^", ms=7, color=col, zorder=5)
                if single and k == len(shown_cases) // 2:
                    # Um calombo de exemplo, ampliado; os outros só marcados.
                    fac = float(np.clip(0.03 / max(float(np.max(np.abs(dy))), 1e-9), 1.0, 400.0))
                    sel = np.abs(dy) > 0.03 * np.max(np.abs(dy))
                    ax.plot(xy0[:, 0], np.where(sel, xy0[:, 1] + fac * dy, np.nan), color=col, lw=1.2,
                            alpha=0.7, zorder=4)
                anchor = (float(xy0[kk, 0]), float(xy0[kk, 1]))
                continue
            if xy.shape != xy0.shape:
                continue
            dy = xy[:, 1] - xy0[:, 1]
            peak = float(np.max(np.abs(dy)))
            if peak <= 1e-12:
                continue
            y_ex = xy0[:, 1] + factor * dy
            if global_shape and not single:
                kk = int(np.argmax(np.abs(dy)))
                ax.plot([xy0[kk, 0]], [xy0[kk, 1]], marker="o", ms=6, color=col, zorder=5)
                anchor = (float(xy0[kk, 0]), float(xy0[kk, 1]))
                continue
            if global_shape:
                ax.plot(xy0[:, 0], y_ex, color=col, lw=lw, alpha=alpha, zorder=4)
            else:
                sel = np.abs(dy) > 0.02 * peak
                ax.plot(xy0[:, 0], np.where(sel, y_ex, np.nan), color=col, lw=lw, alpha=alpha, zorder=4)
            kk = int(np.argmax(np.abs(dy)))
            anchor = (float(xy0[kk, 0]), float(y_ex[kk]))
            if single:
                handles.append(Line2D([], [], color=col, lw=lw, alpha=alpha, label=_level_text(c)))

        # Caixa de texto
        title = f"{SHORT.get(fam, fam)} {_level_text(strongest)}" if fam != "chordwise" else SHORT[fam]
        effects = _effect_lines(d, fam)
        if factor > 1.0 and fam not in ("roughness", "chordwise"):
            title += f"\n(desenho ×{factor:.0f})"
        # Na visão geral as caixas são curtas (cabem lado a lado); o detalhe
        # do que foi configurado aparece ao escolher a imperfeição.
        body = effects or (_config_lines(fam, d.config) if single else [])
        txt = title + ("\n" + "\n".join(body) if body else "")
        bbox = dict(boxstyle="round,pad=0.45", fc=card, ec=col, lw=1.6)
        if compact:
            items.append((fam, col, anchor, title.replace("\n(desenho ", " (").replace("\n", " "),
                          _compact_effects(d, fam)))
            continue
        if single:
            ax.text(0.01, 0.985, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9, color=text,
                    bbox=bbox, zorder=6)
        else:
            bx, by = BOXES.get(fam, (0.0, 0.25))
            ax.annotate(txt, xy=anchor if anchor else (0.5, 0.0), xycoords="data", xytext=(bx, by),
                        textcoords="axes fraction", va="top", fontsize=8, color=text, bbox=bbox,
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.3), zorder=6)

    if compact and items:
        left = 0.56 if d.result is not None else 0.64        # com resultado, cada item tem uma linha a mais
        lax = fig.add_axes([left, 0.02, 0.99 - left, 0.95])
        lax.set_axis_off()
        y = 1.0
        step = 1.0 / max(len(items), 1)
        for n, (fam, col, anchor, title, lines) in enumerate(items, start=1):
            if anchor is not None:
                ax.annotate(str(n), xy=anchor, xytext=(0, 16 if anchor[1] >= 0 else -16), textcoords="offset points",
                            ha="center", va="center", fontsize=8, color=card, fontweight="bold",
                            bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec=col),
                            arrowprops=dict(arrowstyle="-", color=col, lw=1.0), zorder=7)
            lax.text(0.0, y, f" {n} ", fontsize=8, color=card, fontweight="bold", va="top",
                     bbox=dict(boxstyle="circle,pad=0.2", fc=col, ec=col), transform=lax.transAxes)
            title = title.replace("Folga no bordo de fuga", "Folga no BF").replace("Bordo de ataque", "Raio do BA")
            lax.text(0.10, y, title + ("\n" + lines if lines else ""), fontsize=7 if lines else 8, color=text,
                     va="top", transform=lax.transAxes, linespacing=1.3)
            y -= step
    if single and handles:
        ax.legend(handles=handles, title="níveis (mais forte = mais opaco)", loc="lower right", fontsize=8,
                  title_fontsize=8, frameon=False, labelcolor=text)
        leg = ax.get_legend()
        if leg is not None:
            leg.get_title().set_color(muted)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.08, 1.08)
    # Visão geral: espaço para as caixas em cima e embaixo; uma só ou lista ao
    # lado: perfil maior.
    ax.set_ylim(*((-0.20, 0.30) if single else (-0.16, 0.22) if compact else (-0.38, 0.44)))
    ax.set_xlabel("x/c")
    if not compact:                         # no painel estreito, a letra sairia da figura
        ax.set_ylabel("y/c")
    ax.grid(False)
    when = "efeito do nível mais forte, em relação ao perfil ideal" if d.result is not None else \
        "prévia com os valores do formulário (rode para ver o efeito de cada uma)"
    if compact:
        when = "efeito do nível mais forte" if d.result is not None else "prévia do formulário"
    ax.set_title(f"{d.profile}: onde fica cada imperfeição · {when}" if focus == "all" else
                 f"{d.profile}: {LABELS.get(focus, focus).lower()} · todos os níveis configurados",
                 fontsize=9, color=text, loc="left") if not compact else \
        fig.text(0.01, 0.985, f"{d.profile} · {when}", fontsize=9, color=text, va="top", ha="left")
