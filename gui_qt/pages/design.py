"""Pré-dimensionamento rápido (PySide6): calculadoras de primeira ordem.

Mesmos cálculos e campos da aba clássica (``gui/design_interface.py``); os
campos ficam em ``config.design`` (mesmas chaves), então o projeto abre igual
nas duas interfaces.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QMessageBox, QPlainTextEdit, QPushButton,
    QVBoxLayout,
)

from design import quick
from gui_qt.pages.spec import SpecPage
from gui_qt.widgets import ComboBox, Card, Choice, ChartDeck, Grid, NumField, fill_table, hint, table

MISSION_LABELS = {
    "Carga paga (máx. L/D)": quick.MISSION_PAYLOAD,
    "Velocidade (mín. arrasto)": quick.MISSION_SPEED,
    "STOL (mín. V estol)": quick.MISSION_STOL,
}
VERDICTS = {
    "seguro": "SEGURO: margem confortável sobre o critério físico.",
    "margem_baixa": "ALERTA: margem baixa; cuidado em pousos e rotações bruscas.",
    "cauda_fraca": "PERIGO: o perfil da cauda estola antes de trimar o CLmax da asa.",
}

#: (chave, rótulo, padrão, tipo, dica) de cada bloco; as chaves são as da aba clássica.
FIELDS: Dict[str, List[Tuple[str, str, Any, str, str]]] = {
    "profile": [("cl_max", "CLmax", 1.6, "float", ""), ("cd", "CD de operação", 0.020, "float", ""),
                ("cm", "CM¼", -0.10, "float", ""), ("altitude", "Altitude [m]", 600.0, "float", ""),
                ("delta_t", "ΔT ISA [°C]", 10.0, "float", "Dia quente: +10 a +15 °C sobre a ISA.")],
    "wing": [("speed", "V projeto [m/s]", 14.0, "float", ""), ("empty_mass", "Massa sem asa [kg]", 6.0, "float", ""),
             ("area_density", "Asa [kg/m²]", 0.8, "float", ""), ("cl_margin", "Margem sobre CLmax", 1.2, "float", ""),
             ("c_min", "Corda mín [m]", 0.25, "float", ""), ("c_max", "Corda máx [m]", 0.50, "float", ""),
             ("b_min", "Envergadura mín [m]", 1.5, "float", ""), ("b_max", "Envergadura máx [m]", 2.6, "float", "")],
    "wing3d": [("w3_cl", "CL de operação", 1.0, "float", ""), ("w3_b", "Envergadura [m]", 2.0, "float", ""),
               ("w3_cr", "Corda raiz [m]", 0.40, "float", ""), ("w3_ct", "Corda ponta [m]", 0.25, "float", "")],
    "takeoff": [("to_mass", "Massa total [kg]", 12.0, "float", ""), ("to_v", "V decolagem [m/s]", 12.0, "float", ""),
                ("to_run", "Pista [m]", 50.0, "float", ""), ("to_power", "Potência [W]", 700.0, "float", ""),
                ("to_prop", "Hélice [pol]", 15.0, "float", "")],
    "power": [("pc_mass", "Massa [kg]", 12.0, "float", ""), ("pc_area", "Área asa [m²]", 0.9, "float", ""),
              ("pc_span", "Envergadura [m]", 2.4, "float", ""),
              ("pc_parasite", "Σ CD·S parasita [m²]", 0.012, "float",
               "Fuselagem, trem, empenagem: some Cd·área frontal de cada item."),
              ("pc_mah", "Bateria [mAh]", 5000, "float", ""), ("pc_cells", "Células LiPo", 4, "int", "")],
    "stability": [("st_mac", "Corda média [m]", 0.38, "float", ""), ("st_sw", "Área asa [m²]", 0.9, "float", ""),
                  ("st_bw", "Envergadura [m]", 2.4, "float", ""), ("st_sh", "Área EH [m²]", 0.16, "float", ""),
                  ("st_bh", "Envergadura EH [m]", 0.8, "float", ""), ("st_lt", "Braço da cauda [m]", 0.85, "float", ""),
                  ("st_sm", "Margem estática [%]", 10.0, "float", ""),
                  ("st_clt", "CLmax perfil EH", 0.9, "float", "NACA 0009 ≈ 0,9; 0012 ≈ 1,2; placa plana ≈ 0,6.")],
    "spar": [("sp_mass", "Massa [kg]", 12.0, "float", ""), ("sp_span", "Envergadura [m]", 2.4, "float", ""),
             ("sp_diam", "Diâmetro [mm]", 16.0, "float", ""), ("sp_wall", "Parede [mm]", 1.0, "float", ""),
             ("sp_n", "Fator de carga n", 3.0, "float", "")],
}
LABELS = {key: label for items in FIELDS.values() for key, label, *_r in items}


class DesignPage(SpecPage):
    attr = "design_tab"
    title = "Pré-dimensionamento rápido"
    pills = ("asa por missão", "potência · cauda · longarina")
    run_text = "Dimensionar a asa (perfil escolhido)"
    uses_folder = False

    def __init__(self, app: Any) -> None:
        self.f: Dict[str, NumField] = {}
        self._profiles: Dict[str, Dict[str, float]] = {}
        self._rows: List[quick.WingSizing] = []
        self._sections: List[Tuple[str, List[str]]] = []
        self.sizing: Optional[quick.WingSizing] = None
        self._last_cg: Optional[float] = None
        self._curve = None
        self._views: Dict[str, Tuple[Any, str]] = {}
        super().__init__(app)
        self.cancel_button.hide()
        self.run_bar.hide()                   # resposta na hora: não há o que acompanhar

    def _build_outputs_card(self) -> None:
        self.generate_plots, self.generate_report = QCheckBox(), QCheckBox()

    def _grid(self, card: Card, block: str, cols: int = 2) -> None:
        g = Grid(cols)
        for key, label, default, kind, tip in FIELDS[block]:
            self.f[key] = g.add(label, NumField(default, kind), tip)
            self.f[key].editingFinished.connect(self._fields_changed)
        card.add_layout(g)

    def _buttons(self, card: Card, *items) -> None:
        row = QHBoxLayout()
        for text, fn in items:
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        card.add_layout(row)

    def extra_form_top(self, form: QVBoxLayout) -> None:
        c = Card("Perfil de referência e atmosfera")
        self.profile_combo = ComboBox()
        self.profile_combo.currentTextChanged.connect(lambda *_: self._fill_profile())
        c.add(self.profile_combo)
        self._buttons(c, ("Importar perfis da Seleção (Perfil 2D)", self.import_selection))
        self._grid(c, "profile")
        self.rho_label = hint("")
        c.add(self.rho_label)
        form.addWidget(c)

        c = Card("1 · Dimensionamento da asa (varredura)")
        self.mission = Choice({v: k for k, v in MISSION_LABELS.items()})
        c.add(self.mission)
        self._grid(c, "wing")
        self._buttons(c, ("Dimensionar este perfil", self.size_one), ("Ranquear todos os importados", self.size_all))
        form.addWidget(c)
        c = Card("2 · Asa trapezoidal 3D")
        self._grid(c, "wing3d")
        self._buttons(c, ("Calcular asa 3D", self.calc_wing3d))
        form.addWidget(c)
        c = Card("3 · Orçamento de arrasto na decolagem")
        self._grid(c, "takeoff")
        self._buttons(c, ("Calcular orçamento", self.calc_takeoff))
        form.addWidget(c)
        c = Card("4 · Curva de potência e autonomia")
        self._grid(c, "power")
        self._buttons(c, ("Usar a asa dimensionada", self.use_sizing), ("Calcular curva", self.calc_power))
        form.addWidget(c)
        c = Card("5 · Ponto neutro, CG e empenagem")
        self._grid(c, "stability")
        self._buttons(c, ("Calcular estabilidade e cauda", self.calc_stability))
        form.addWidget(c)
        c = Card("6 · Longarina (flexão na raiz)")
        self._grid(c, "spar")
        self.sp_mat = Choice(list(quick.SPAR_MATERIALS))
        c.add(self.sp_mat)
        self._buttons(c, ("Verificar longarina", self.calc_spar))
        form.addWidget(c)
        c = Card("Saídas")
        self._buttons(c, ("Enviar para a Geometria", self.send_to_aircraft),
                      ("Relatório HTML…", self.export_report), ("Limpar", self.clear_results))
        form.addWidget(c)
        for key in ("altitude", "delta_t"):
            self.f[key].textChanged.connect(lambda *_: self._update_rho())
        self._update_rho()

    def build_results(self, results: QVBoxLayout) -> None:
        self.deck = ChartDeck("Gráficos")
        self.deck.available = True
        self.deck.set_views("Gráficos", [])
        results.addWidget(self.deck, 3)
        c = Card("Asas dimensionadas")
        self.rank = table(["Perfil", "b [m]", "c [m]", "AR", "m [kg]", "CL req", "L/D", "Vs [m/s]", "D [N]"])
        self.rank.setSelectionMode(QAbstractItemView.SingleSelection)
        self.rank.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.rank.itemSelectionChanged.connect(self._rank_select)
        self.rank.setMinimumHeight(110)
        c.add(self.rank)
        results.addWidget(c, 2)
        c = Card("Resultados")
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMinimumHeight(140)
        c.add(self.text)
        results.addWidget(c, 2)
        self.summary = self.rank

    def show_rows(self, rows) -> None:
        pass

    # -- utilidades ---------------------------------------------------------- #
    def num(self, key: str) -> float:
        v = self.f[key].get(None)
        if v is None:
            raise ValueError(f"valor inválido em '{LABELS.get(key, key)}'")
        return float(v)

    def rho(self) -> float:
        from performance.atmosphere import air_density

        return air_density(self.num("altitude"), self.num("delta_t"))

    def _update_rho(self) -> None:
        try:
            self.rho_label.setText(f"ρ = {self.rho():.4f} kg/m³ (ISA + ΔT)")
        except ValueError as exc:
            self.rho_label.setText(f"ρ indisponível: {exc}")

    def _guard(self, fn) -> bool:
        try:
            fn()
            return True
        except ValueError as exc:
            QMessageBox.warning(self, "Pré-dimensionamento", str(exc))
            return False

    def write(self, title: str, lines: List[str]) -> None:
        self.text.appendPlainText(f"■ {title}\n" + "\n".join(f"   {ln}" for ln in lines) + "\n")
        self._sections.append((title, list(lines)))
        self._fields_changed()

    def _fields_changed(self) -> None:
        try:
            self.app.app_config.design = self.collect()
        except Exception:  # noqa: BLE001
            pass

    # Rodar = dimensionar o perfil escolhido.
    def start(self) -> None:
        self.size_one()

    # -- perfis ---------------------------------------------------------------- #
    def import_selection(self) -> None:
        result = getattr(self.app.pages.get("selection_tab"), "last_result", None)
        metrics = getattr(result, "metrics", None) or {}
        if not metrics:
            QMessageBox.information(self, "Perfis", "Rode a Seleção (Perfil 2D) primeiro.")
            return
        winners = list(getattr(result, "winners", []) or [])
        names = [n for n in winners if n in metrics] + sorted(n for n in metrics if n not in winners)
        self._profiles = {}
        for n in names:
            m = metrics[n]
            cd = m.get("CDref", float("nan"))
            if not np.isfinite(cd):
                cd = m.get("CDmin", float("nan"))
            if np.isfinite(m.get("CLmax", np.nan)) and np.isfinite(cd):
                self._profiles[n] = {"name": n, "cl_max": float(m["CLmax"]), "cd": float(cd),
                                     "cm": float(m.get("CMref", np.nan))}
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItems(list(self._profiles))
        self.profile_combo.blockSignals(False)
        self._fill_profile()
        self.write("Perfis importados", [f"{len(self._profiles)} perfil(is) com CLmax e CD válidos."])

    def _fill_profile(self) -> None:
        item = self._profiles.get(self.profile_combo.currentText())
        if not item:
            return
        self.f["cl_max"].set(round(item["cl_max"], 4))
        self.f["cd"].set(round(item["cd"], 5))
        if np.isfinite(item["cm"]):
            self.f["cm"].set(round(item["cm"], 4))

    # -- 1 · asa ---------------------------------------------------------------- #
    def _sizing_kwargs(self) -> Dict[str, Any]:
        return dict(mission=self.mission.get() or quick.MISSION_PAYLOAD, speed=self.num("speed"),
                    empty_mass=self.num("empty_mass"), wing_area_density=self.num("area_density"),
                    chord_range=(self.num("c_min"), self.num("c_max")), span_range=(self.num("b_min"),
                                                                                   self.num("b_max")),
                    rho=self.rho(), cl_margin=self.num("cl_margin"))

    def _show_sizing(self, rows: List[quick.WingSizing]) -> None:
        self._rows = list(rows)
        fill_table(self.rank, [[r.profile, f"{r.span:.2f}", f"{r.chord:.3f}", f"{r.aspect_ratio:.1f}",
                                f"{r.mass:.2f}", f"{r.cl_required:.3f}", f"{r.lift_to_drag:.1f}",
                                f"{r.stall_speed:.2f}", f"{r.drag:.2f}"] for r in rows], numeric_from=1)
        if rows:
            self.sizing = rows[0]
            self.rank.selectRow(0)

    def _rank_select(self) -> None:
        r = self.rank.currentRow()
        if 0 <= r < len(self._rows):
            self.sizing = self._rows[r]

    def size_one(self) -> None:
        def run() -> None:
            name = self.profile_combo.currentText() or "perfil"
            r = quick.size_wing(name, self.num("cl_max"), self.num("cd"), **self._sizing_kwargs())
            if r is None:
                raise ValueError("nenhuma combinação de corda e envergadura sustenta o peso nesses limites; "
                                 "aumente a área ou a velocidade.")
            self._show_sizing([r])
            kw = self._sizing_kwargs()
            self._map = (name, quick.wing_map(self.num("cl_max"), self.num("cd"), **kw), r, kw["mission"])
            self.add_view("Mapa corda × envergadura", self._paint_map,
                          "Região viável e o ponto escolhido; cores pelo critério da missão.")
            self.write("Asa dimensionada", [
                f"{r.profile}: b = {r.span:.2f} m, c = {r.chord:.3f} m, S = {r.area:.3f} m², AR = "
                f"{r.aspect_ratio:.1f}",
                f"massa = {r.mass:.2f} kg, CL req = {r.cl_required:.3f}, L/D = {r.lift_to_drag:.1f}",
                f"V estol = {r.stall_speed:.2f} m/s, arrasto = {r.drag:.2f} N"])
        self._guard(run)

    def size_all(self) -> None:
        def run() -> None:
            if not self._profiles:
                raise ValueError("importe os perfis da seleção primeiro")
            rows = quick.rank_profiles_for_mission(list(self._profiles.values()), **self._sizing_kwargs())
            if not rows:
                raise ValueError("nenhum perfil viável nesses limites")
            self._show_sizing(rows)
            self._ranking = rows[:12]
            self.add_view("Ranking dos perfis", self._paint_ranking, "L/D e velocidade de estol da asa ótima de "
                                                                     "cada perfil, na ordem da missão.")
            self.write("Ranking por missão", [f"{i + 1}. {r.profile}  (score {r.score:.4g})"
                                              for i, r in enumerate(rows[:10])])
        self._guard(run)

    def calc_wing3d(self) -> None:
        def run() -> None:
            r = quick.wing_3d(self.num("w3_cl"), self.num("cd"), self.num("w3_b"), self.num("w3_cr"),
                              self.num("w3_ct"))
            self.write("Asa 3D", [
                f"S = {r['area']:.3f} m², AR = {r['aspect_ratio']:.2f}, λ = {r['taper']:.2f}, e = {r['oswald']:.3f}",
                f"CDi = {r['CDi']:.4f}, CD3D = {r['CD_3D']:.4f}, L/D 3D = {r['LD_3D']:.1f}",
                f"CLα 3D = {r['CL_alpha_3D']:.3f} /rad ({math.radians(1) * r['CL_alpha_3D']:.4f} /°)"])
        self._guard(run)

    def calc_takeoff(self) -> None:
        def run() -> None:
            r = quick.takeoff_budget(self.num("to_mass"), self.num("to_v"), self.num("to_run"), self.num("to_power"),
                                     self.num("to_prop"), rho=self.rho())
            self._takeoff = r
            self.add_view("Orçamento da decolagem", self._paint_takeoff,
                          "Tração média na corrida contra aceleração, atrito e o arrasto que sobra.")
            self.write("Decolagem", [
                f"tração estática = {r['thrust_static']:.1f} N, média na corrida = {r['thrust']:.1f} N",
                f"aceleração exige {r['f_accel']:.1f} N, atrito {r['f_roll']:.1f} N",
                f"arrasto aerodinâmico máximo admissível = {r['max_drag']:.1f} N → "
                f"{'VIÁVEL' if r['feasible'] else 'INVIÁVEL'}"])
        self._guard(run)

    def use_sizing(self) -> None:
        r = self.sizing
        if r is None:
            QMessageBox.information(self, "Asa", "Dimensione a asa primeiro (seção 1).")
            return
        for key, v in (("pc_mass", r.mass), ("pc_area", r.area), ("pc_span", r.span), ("st_mac", r.chord),
                       ("st_sw", r.area), ("st_bw", r.span), ("sp_mass", r.mass), ("sp_span", r.span),
                       ("w3_b", r.span), ("w3_cr", r.chord), ("w3_ct", r.chord), ("w3_cl", r.cl_required)):
            self.f[key].set(round(float(v), 4))
        self._fields_changed()

    def calc_power(self) -> None:
        def run() -> None:
            mass, area, span = self.num("pc_mass"), self.num("pc_area"), self.num("pc_span")
            cd0 = self.num("cd") + self.num("pc_parasite") / area
            curve = quick.power_curve(mass, area, span, 0.9 * self.num("cl_max"), cd0, rho=self.rho())
            v_r = curve["v_max_range"]
            i = int(np.argmin(np.abs(curve["speed"] - v_r)))
            e = quick.endurance(float(curve["drag"][i]), v_r, self.num("pc_mah"), int(self.num("pc_cells")))
            j = int(np.argmin(curve["power"]))
            self.write("Potência e autonomia", [
                f"CD0 total = {cd0:.4f}, V estol = {curve['v_stall']:.2f} m/s",
                f"potência mínima = {curve['power'][j]:.1f} W a {curve['speed'][j]:.1f} m/s",
                f"máximo alcance (L/D máx) a {v_r:.1f} m/s: {e['power_w']:.0f} W elétricos, {e['current_a']:.1f} A, "
                f"{e['time_min']:.1f} min, {e['range_km']:.1f} km"])
            self._curve = curve
            self.add_view("Potência requerida", self._paint_power, "Voo nivelado; linhas: V de estol e de L/D máx.")
        self._guard(run)

    def add_view(self, name: str, painter, caption: str) -> None:
        """Acrescenta (ou atualiza) um gráfico da página, que fica aberto nele."""
        self._views[name] = (painter, caption)
        self.deck.set_views("Gráficos", [(n, f, c) for n, (f, c) in self._views.items()])
        try:
            self.deck.select("Gráficos", name)
        except Exception:  # noqa: BLE001 - versões do ChartDeck sem seleção por nome
            pass

    def _series(self):
        pal = getattr(self.app, "palette", None)
        return tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73", "#CC79A7"))

    def _paint_map(self, fig) -> None:
        name, m, best, mission = self._map
        ax = fig.add_subplot(111)
        key, label = {quick.MISSION_SPEED: ("drag", "Arrasto [N]"),
                      quick.MISSION_PAYLOAD: ("ld", "L/D")}.get(mission, ("v_stall", "V estol [m/s]"))
        z = np.where(m["feasible"], m[key], np.nan)
        cs = ax.contourf(m["chord"], m["span"], z, levels=14, cmap="viridis")
        fig.colorbar(cs, ax=ax, label=label)
        ax.contour(m["chord"], m["span"], m["feasible"].astype(float), levels=[0.5], colors="#888888",
                   linewidths=1.0, linestyles="--")
        ax.plot([best.chord], [best.span], marker="*", ms=16, color=self._series()[1], mec="white",
                label=f"escolhida: c = {best.chord:.3f} m, b = {best.span:.2f} m")
        ax.set_xlabel("Corda [m]")
        ax.set_ylabel("Envergadura [m]")
        ax.grid(False)
        ax.set_title(f"{name}: região viável (fora dela, branco)")
        ax.legend(fontsize=8, loc="lower right")

    def _paint_ranking(self, fig) -> None:
        rows = self._ranking
        s = self._series()
        ax = fig.add_subplot(111)
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [r.lift_to_drag for r in rows], color=s[0], label="L/D")
        ax.set_yticks(y, [r.profile for r in rows], fontsize=8)
        ax.set_xlabel("L/D na velocidade de projeto")
        ax2 = ax.twiny()
        ax2.plot([r.stall_speed for r in rows], y, "o", color=s[1], label="V estol")
        ax2.set_xlabel("V estol [m/s]", color=s[1])
        ax.set_title("Ranking dos perfis pela missão (o primeiro é o melhor)", fontsize=10)

    def _paint_takeoff(self, fig) -> None:
        r = self._takeoff
        s = self._series()
        ax = fig.add_subplot(111)
        names = ["tração média", "aceleração", "atrito", "arrasto admissível"]
        vals = [r["thrust"], r["f_accel"], r["f_roll"], r["max_drag"]]
        colors = [s[0], s[1], s[2 % len(s)], s[3 % len(s)] if r["feasible"] else "#E5484D"]
        ax.bar(names, vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f} N", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_ylabel("Força [N]")
        ax.set_title("Decolagem: " + ("VIÁVEL" if r["feasible"] else "INVIÁVEL") + " (tração = soma das outras)")

    def _paint_stability(self, fig) -> None:
        mac, x_np, x_cg, sm = self._stab
        s = self._series()
        ax = fig.add_subplot(111)
        ax.barh([0], [mac * 1000], color="#8C8C8C", alpha=0.35, height=0.4)
        ax.axvline(x_np * 1000, color=s[0], lw=2, label=f"ponto neutro ({x_np / mac * 100:.1f} % da corda)")
        ax.axvline(x_cg * 1000, color=s[1], lw=2, ls="--", label=f"CG recomendado ({x_cg / mac * 100:.1f} %)")
        ax.annotate("", xy=(x_np * 1000, 0.3), xytext=(x_cg * 1000, 0.3),
                    arrowprops=dict(arrowstyle="<->", color="#888888"))
        ax.text((x_np + x_cg) * 500, 0.34, f"ME {sm * 100:.0f} %", ha="center", fontsize=9)
        ax.set_yticks([])
        ax.set_ylim(-0.35, 0.6)
        ax.set_xlabel("Posição a partir do bordo de ataque [mm]")
        ax.set_xlim(-0.05 * mac * 1000, 1.05 * mac * 1000)
        ax.set_title("Corda média aerodinâmica")
        ax.legend(fontsize=8, loc="upper right")

    def _paint_spar(self, fig) -> None:
        r, material = self._spar
        s = self._series()
        strength = quick.SPAR_MATERIALS[material][0]
        ax = fig.add_subplot(111)
        ax.bar(["tensão na raiz", "resistência"], [r["stress"], strength], color=[s[1], s[0]])
        ax.axhline(strength / 1.5, color="#888888", ls="--", lw=1, label="limite com FS 1,5")
        ax.set_ylabel("MPa")
        ax.set_title(f"Longarina ({material}): FS = {r['safety_factor']:.2f}")
        ax.legend(fontsize=8)

    def _paint_power(self, fig) -> None:
        c = self._curve
        pal = getattr(self.app, "palette", None)
        s = tuple(getattr(pal, "series", ()) or ("#0072B2", "#D55E00", "#009E73"))
        ax = fig.add_subplot(111)
        ax.plot(c["speed"], c["power"], color=s[1 % len(s)], lw=2, label="P requerida")
        ax.axvline(c["v_stall"], color=s[2 % len(s)], ls="--", lw=1.2, label="V estol")
        ax.axvline(c["v_max_range"], color=s[3 % len(s)], ls=":", lw=1.4, label="L/D máx")
        ax.set_xlabel("V [m/s]")
        ax.set_ylabel("Potência no eixo [W]")
        ax.set_title("Curva de potência requerida (voo nivelado)")
        ax.legend(fontsize=8)

    def calc_stability(self) -> None:
        def run() -> None:
            mac, sw = self.num("st_mac"), self.num("st_sw")
            npnt = quick.neutral_point(mac, sw, self.num("st_bw"), self.num("st_sh"), self.num("st_lt"),
                                       tail_span=self.num("st_bh"))
            sm = self.num("st_sm") / 100.0
            x_cg = quick.recommended_cg(npnt["x_np"], mac, sm)
            self._last_cg = x_cg
            self._stab = (mac, npnt["x_np"], x_cg, sm)
            self.add_view("CG e ponto neutro", self._paint_stability, "Posições na corda média a partir do bordo "
                                                                      "de ataque.")
            tail = quick.tail_sizing(sw, mac, self.num("st_lt"), self.num("cm"), self.num("cl_max"),
                                     self.num("st_clt"), static_margin=sm)
            self.write("Estabilidade longitudinal", [
                f"V_H = {npnt['tail_volume']:.3f}, dε/dα = {npnt['downwash_gradient']:.3f}",
                f"ponto neutro a {npnt['x_np'] * 1000:.0f} mm do BA ({npnt['h_n'] * 100:.1f}% da corda)",
                f"CG para ME de {sm * 100:.0f}%: {x_cg * 1000:.0f} mm do BA ({x_cg / mac * 100:.1f}% da corda)",
                f"EH por estabilidade: {tail['area_stability']:.4f} m²; por trimagem no CLmax: "
                f"{tail['area_trim']:.4f} m²",
                VERDICTS[tail["verdict"]] + f" (folga {tail['slack'] * 100:.0f}%)"])
        self._guard(run)

    def calc_spar(self) -> None:
        def run() -> None:
            r = quick.spar_check(self.num("sp_mass"), self.num("sp_span"), self.num("sp_diam"), self.sp_mat.get(),
                                 self.num("sp_n"), wall_mm=self.num("sp_wall"))
            fs = r["safety_factor"]
            status = "OK" if fs >= 1.5 else ("NO LIMITE" if fs >= 1.0 else "ROMPE")
            self._spar = (r, self.sp_mat.get())
            self.add_view("Longarina", self._paint_spar, "Tensão de flexão na raiz contra a resistência do material.")
            self.write("Longarina", [f"M raiz (elíptico) = {r['moment']:.1f} N·m, σ máx = {r['stress']:.1f} MPa",
                                     f"fator de segurança = {fs:.2f} → {status}"])
        self._guard(run)

    # -- persistência (config.design, mesmas chaves da aba clássica) -------------- #
    def collect(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {k: w.text() for k, w in self.f.items()}
        data["mission"] = next((k for k, v in MISSION_LABELS.items() if v == self.mission.get()), "")
        data["spar_material"] = self.sp_mat.get()
        data["profile"] = self.profile_combo.currentText()
        return data

    def restore_fields(self, data: Dict[str, Any]) -> None:
        for key, value in (data or {}).items():
            if key in self.f and value not in (None, ""):
                try:
                    self.f[key].set(float(str(value).replace(",", ".")))
                except ValueError:
                    pass
        if data.get("mission") in MISSION_LABELS:
            self.mission.set(MISSION_LABELS[data["mission"]])
        if data.get("spar_material") in quick.SPAR_MATERIALS:
            self.sp_mat.set(data["spar_material"])
        self._update_rho()

    def load_from_config(self, config) -> None:
        super().load_from_config(config)
        design = getattr(config, "design", None) or {}
        if design:
            self.restore_fields(design)
        else:
            m = config.performance.mission
            self.f["altitude"].set(m.altitude_m)
            self.f["delta_t"].set(m.temperature_offset_c)
            self._update_rho()

    def apply_to_config(self, config) -> None:
        config.design = self.collect()

    # -- saídas -------------------------------------------------------------- #
    def clear_results(self) -> None:
        self.text.clear()
        self._sections.clear()
        self._curve = None
        self._views.clear()
        self.deck.set_views("Gráficos", [])

    def clear_result(self) -> None:
        self.clear_results()

    def export_report(self, path: str = "") -> Optional[Path]:
        from iolayer.report import ReportBuilder

        if not self._sections:
            QMessageBox.information(self, "Relatório", "Nenhum cálculo feito ainda.")
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Salvar relatório", "predimensionamento.html", "HTML (*.html)")
            if not path:
                return None
        report = ReportBuilder("Pré-dimensionamento", f"Perfil: {self.profile_combo.currentText() or '(manual)'}")
        report.key_values({"CLmax": self.f["cl_max"].text(), "CD de operação": self.f["cd"].text(),
                           "CM¼": self.f["cm"].text(), "Altitude [m]": self.f["altitude"].text(),
                           "ΔT ISA [°C]": self.f["delta_t"].text(), "ρ [kg/m³]": f"{self.rho():.4f}"}, "Entradas")
        for title, lines in self._sections:
            report.heading(title, 3)
            report.paragraph("<br>".join(lines))
        if self._curve is not None:
            from matplotlib.figure import Figure

            fig = Figure(figsize=(7, 4))
            self._paint_power(fig)
            img = Path(path).with_suffix(".png")
            fig.savefig(img, dpi=140, bbox_inches="tight")
            report.image(img, "Curva de potência requerida")
        report.note("Modelos de primeira ordem. Desempenho e a análise completa da aeronave fazem estes cálculos "
                    "com física completa.")
        report.save(path)
        self.app.set_status(f"Relatório gravado em {path}.")
        return Path(path)

    def send_to_aircraft(self) -> None:
        def run() -> None:
            from aircraft.geometry import Aircraft
            from iolayer.file_manager import prepare_workspace
            from xfoil.geometry import Airfoil

            r = self.sizing
            if r is None:
                raise ValueError("dimensione a asa primeiro (seção 1)")
            if self._last_cg is None:
                self.calc_stability()
            if self._last_cg is None:
                raise ValueError("calcule a estabilidade primeiro (seção 5)")
            cfg = self.app.app_config
            folder = prepare_workspace(cfg).inputs / "profiles_aircraft"
            folder.mkdir(parents=True, exist_ok=True)
            wing_name = self._export_wing_airfoil(r.profile, folder)
            if not any(p.stem.lower().replace(" ", "") == "naca0009" for p in folder.glob("*.dat")):
                Airfoil.naca4("0009").to_dat(folder / "NACA0009.dat")
            data = quick.aircraft_from_sizing(
                name=f"predim_{wing_name}", wing_airfoil=wing_name, span=r.span, chord=r.chord, mass=r.mass,
                tail_area=self.num("st_sh"), tail_span=self.num("st_bh"), tail_arm=self.num("st_lt"),
                cg_x=self._last_cg, extra_cd0=self.num("pc_parasite") / r.area)
            plane = Aircraft.from_dict(data)
            plane.validate()
            target = Path("config") / "aeronave_predimensionada.yaml"
            plane.save(target)
            cfg.performance.mission.altitude_m = self.num("altitude")
            cfg.performance.mission.temperature_offset_c = self.num("delta_t")
            self.app.plane.set(plane, str(target))
            self.write("Enviado para a Geometria", [
                f"aeronave gravada em {target}", f"perfil da asa: {wing_name} (copiado para {folder})",
                f"CG a {self._last_cg * 1000:.0f} mm do BA, massa vazia {r.mass:.2f} kg",
                "deriva por volume de cauda vertical 0,04; ajuste na Geometria"])
            self.app.goto("geometry_page")
        self._guard(run)

    def _export_wing_airfoil(self, name: str, folder: Path) -> str:
        from iolayer.file_manager import safe_filename

        result = getattr(self.app.pages.get("selection_tab"), "last_result", None)
        foil = (getattr(result, "airfoils", None) or {}).get(name)
        if foil is None:
            raise ValueError(f"geometria de '{name}' não encontrada na última seleção; para uma polar importada, "
                             "coloque o .dat em inputs/profiles_aircraft")
        stem = safe_filename(name)
        target = folder / f"{stem}.dat"
        if foil.source and Path(foil.source).is_file():
            if Path(foil.source).resolve() != target.resolve():
                shutil.copy2(foil.source, target)
        else:
            foil.to_dat(target)
        return stem
