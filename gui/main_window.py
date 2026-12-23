"""Janela principal da aplicação."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, List, Optional

from core.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from gui import prefs
from gui.active_profile import ActiveProfile, optimized_candidates, winner_file
from core.logging_setup import get_logger, setup_logging
from core.missions import apply_mission
from gui.aero_extra_tabs import DragPolarTab, HingeTab, SlipstreamTab
from gui.airfoil_tools import AirfoilEditorTab, FlapTab, TunnelTab
from gui.aircraft_interface import AircraftTab
from gui.design_interface import DesignTab
from gui.flow_interface import FlowTab
from gui.openfoam_interface import OpenFoamTab
from gui.stall_interface import StallTab
from gui.mission_interface import MissionTab
from gui.optimization_interface import OptimizationTab
from gui.selection_interface import SelectionTab
from gui.sensitivity_interface import SensitivityTab
from gui.tab_actions import install as _install_tab_actions

_install_tab_actions()
from iolayer.file_manager import prepare_workspace
from xfoil.runner import check_xfoil

logger = get_logger(__name__)


class MainWindow(tk.Tk):
    """Janela principal com as três abas de trabalho.

    Args:
        config_path: Configuração inicial a carregar.
    """

    def __init__(self, config_path: Optional[Path | str] = None) -> None:
        from gui.hidpi import apply_scaling

        super().__init__()
        self.ui_scale = apply_scaling(self)
        self.title("FoilGuard Studio")
        s = self.ui_scale
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(prefs.get("geometry") or f"{min(int(1360 * s), sw - 40)}x{min(int(880 * s), sh - 80)}")
        self.minsize(min(int(1100 * s), sw - 40), min(int(700 * s), sh - 80))
        if prefs.get("zoomed"):
            try:
                self.state("zoomed")
            except tk.TclError:
                pass

        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.app_config: AppConfig = self._load_initial_config()
        # Projeto aberto: um arquivo escolhido pelo usuário (a configuração
        # padrão do programa não conta, para "Salvar" não sobrescrevê-la).
        self.project_path: Optional[Path] = Path(config_path) if config_path else None
        self.active = ActiveProfile(self)
        self.cost_factors = dict(prefs.get("cost_factors", {}) or {})
        self.advanced_mode = tk.BooleanVar(value=bool(prefs.get("advanced_mode", False)))
        self.full_text = tk.BooleanVar(value=bool(prefs.get("full_text", False)))
        self.report_mode = tk.BooleanVar(value=prefs.get("nav_mode", "projeto") == "relatorio")

        prepare_workspace(self.app_config)
        setup_logging(
            Path(self.app_config.runtime.outputs_dir) / "logs",
            self.app_config.runtime.log_level,
        )

        from gui import theme

        self.dark_mode = tk.BooleanVar(value=theme.load_preference())
        self._build_menu()
        self._build_layout()
        self._load_tabs_from_config()
        theme.init(self, self.dark_mode.get())
        self._apply_menubar(self.dark_mode.get())
        self.bind_all("<Control-d>", lambda _e: self._toggle_dark(flip=True))
        self._bind_shortcuts()
        self.active.subscribe(self._on_active_changed)
        self._on_active_changed()
        self._update_title()
        self.after(400, self._check_xfoil)
        self.after(600, self._finish_ui)

    # ------------------------------------------------------------------ #
    def _load_initial_config(self) -> AppConfig:
        """Carrega a configuração inicial, caindo nos padrões em caso de erro."""
        try:
            return load_config(self.config_path)
        except (ConfigError, OSError) as exc:
            logger.error("Falha ao carregar %s: %s", self.config_path, exc)
            messagebox.showwarning(
                "Configuração",
                f"Não foi possível carregar {self.config_path}:\n{exc}\n\n"
                "Os valores padrão serão usados.",
            )
            from core.presets import apply_configuration_preset

            config = AppConfig()
            apply_configuration_preset(config, "wing")
            return config

    def _menu_spec(self):
        """Menus: ``[(rótulo, [(tipo, rótulo, comando, atalho, variável)…])…]``."""
        return [
            ("Arquivo", [
                ("command", "Novo projeto (assistente)…", self.new_project, "Ctrl+N", None),
                ("command", "Abrir projeto…", self.load_configuration, "Ctrl+O", None),
                ("cascade", "Projetos recentes", self._recent_items),
                ("command", "Salvar projeto", self.save_project, "Ctrl+S", None),
                ("command", "Salvar projeto como…", self.save_configuration, "Ctrl+Shift+S", None),
                ("separator",),
                ("cascade", "Qualidade das análises", self._quality_items),
                ("separator",),
                ("command", "Relatório consolidado do projeto (LaTeX)…", self.export_latex, "Ctrl+Shift+E", None),
                ("separator",),
                ("command", "Sair", self._on_close, None, None),
            ]),
            ("Ferramentas", [
                ("command", "Verificar ambiente…", self.show_environment, None, None),
                ("command", "Histórico de execuções…", self.show_history, "Ctrl+Shift+H", None),
                ("separator",),
                ("check", "Fluxo do relatório de aerodinâmica", self._report_mode_toggled, None, self.report_mode),
                ("command", "Painel do relatório de aerodinâmica", lambda: self.set_nav_mode("relatorio", "report_page"),
                 None, None),
                ("separator",),
                ("command", "Verificar instalação do XFOIL", self._check_xfoil_dialog, None, None),
                ("command", "Definir caminho do XFOIL…", self._set_xfoil_path, None, None),
                ("separator",),
                ("command", "Limpar cache de análises", self._clear_cache, None, None),
            ]),
            ("Exibir", [
                ("check", "Modo avançado (todas as opções)", self._advanced_toggled, "Ctrl+M", self.advanced_mode),
                ("check", "Explicações completas nas abas", self._full_text_toggled, None, self.full_text),
                ("check", "Modo noturno", self._toggle_dark, "Ctrl+D", self.dark_mode),
            ]),
            ("Ajuda", [
                ("command", "Manual desta aba", lambda: self.open_manual(), "F1", None),
                ("command", "Manual completo", lambda: self.open_manual("all"), None, None),
                ("command", "Atalhos de teclado", self._shortcuts_help, None, None),
                ("separator",),
                ("command", "Sobre", self._about, None, None),
            ]),
        ]

    def _fill_menu(self, menu: tk.Menu, items) -> None:
        for item in items:
            if item[0] == "separator":
                menu.add_separator()
            elif item[0] == "cascade":
                sub = tk.Menu(menu, tearoff=0, postcommand=None)
                builder = item[2]
                menu.add_cascade(label=item[1], menu=sub)
                sub.configure(postcommand=lambda sub=sub, builder=builder: self._rebuild(sub, builder))
                self._rebuild(sub, builder)
            elif item[0] == "check":
                menu.add_checkbutton(label=item[1], command=item[2], accelerator=item[3] or "",
                                     variable=item[4])
            else:
                menu.add_command(label=item[1], command=item[2], accelerator=item[3] or "")

    def _rebuild(self, menu: tk.Menu, builder) -> None:
        menu.delete(0, "end")
        entries = builder()
        if not entries:
            menu.add_command(label="(vazio)", state="disabled")
        for entry in entries:
            if entry[0] == "radio":
                menu.add_radiobutton(label=entry[1], command=entry[2], variable=entry[3], value=entry[1])
            else:
                menu.add_command(label=entry[1], command=entry[2])

    def _recent_items(self):
        return [("command", p, lambda p=p: self.open_project(p)) for p in prefs.recent_projects()]

    def _quality_items(self):
        from core.project import QUALITY_LEVELS, detect_quality

        if not hasattr(self, "_quality_var"):
            self._quality_var = tk.StringVar()
        self._quality_var.set(detect_quality(self.app_config))
        return [("radio", lvl, lambda lvl=lvl: self.apply_quality(lvl), self._quality_var) for lvl in QUALITY_LEVELS]

    def _build_menu(self) -> None:
        """Monta a barra de menus nativa e a barra própria do modo noturno.

        A barra nativa do Windows não aceita cores; no modo noturno ela é
        trocada por uma barra feita de botões, que segue o tema.
        """
        menubar = tk.Menu(self)
        for label, items in self._menu_spec():
            sub = tk.Menu(menubar, tearoff=0)
            self._fill_menu(sub, items)
            menubar.add_cascade(label=label, menu=sub)
        self.native_menubar = menubar

        bar = ttk.Frame(self, style="Menubar.TFrame")
        for label, items in self._menu_spec():
            button = ttk.Menubutton(bar, text=label, style="Menubar.TMenubutton", width=len(label))
            sub = tk.Menu(button, tearoff=0)
            self._fill_menu(sub, items)
            button.configure(menu=sub)
            button.pack(side="left")
        self.custom_menubar = bar
        self.configure(menu=menubar)

    def _apply_menubar(self, dark: bool) -> None:
        if dark:
            self.configure(menu="")
            self.custom_menubar.grid(row=0, column=0, sticky="ew")
        else:
            self.custom_menubar.grid_remove()
            self.configure(menu=self.native_menubar)

    def _build_layout(self) -> None:
        """Abas em dois níveis, agrupadas pela etapa do projeto, e barras de estado."""
        from gui.aircraft3d_tabs import (
            GeometryPage, aircraft_plots, SettingsPage, TailWakeTab, WingletTab, static_rows, structure_rows, takeoff_rows,
            vn_rows,
        )
        from gui.flight_tabs import FlightTab, ctrl_rows, dyn_rows, flight_figures, wb_rows
        from gui.home import HomePage

        from gui.sidebar import Sidebar, hide_tab_strips

        self.rowconfigure(3, weight=1)
        self.columnconfigure(0, weight=1)

        self._build_project_bar()

        body = ttk.Frame(self)
        body.grid(row=3, column=0, sticky="nsew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(2, weight=1)
        hide_tab_strips(ttk.Style(self))
        notebook = ttk.Notebook(body, style="Bare.TNotebook")
        self.notebook = notebook
        notebook.grid(row=0, column=2, sticky="nsew")
        ttk.Separator(body, orient="vertical").grid(row=0, column=1, sticky="ns")
        self._locations = {}
        self._chains = {}

        def group(title):
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=f"  {title}  ")
            sub = ttk.Notebook(frame, style="Bare.TNotebook")
            sub.pack(fill="both", expand=True)
            self._chains[id(sub)] = [(notebook, frame)]
            return frame, sub

        def area(parent_nb, title):
            """Terceiro nível: uma área (Aerodinâmica, Estabilidade…) dentro de um grupo."""
            frame = ttk.Frame(parent_nb)
            parent_nb.add(frame, text=f"  {title}  ")
            sub = ttk.Notebook(frame, style="Bare.TNotebook")
            sub.pack(fill="both", expand=True)
            self._chains[id(sub)] = self._chains[id(parent_nb)] + [(parent_nb, frame)]
            return frame, sub

        def add(sub, frame, attr, widget, text):
            setattr(self, attr, widget)
            try:
                widget._attr_name = attr
            except AttributeError:
                pass
            sub.add(widget, text=f"  {text}  ")
            self._locations[attr] = self._chains[id(sub)] + [(sub, widget)]

        steps = [
            ("1 · Perfil (2D)", "Escolha e refino do perfil com o XFOIL.",
             [("Seleção (TOPSIS)", "selection_tab"), ("Otimização", "optimization_tab"),
              ("Editor de perfil", "editor_tab"), ("Flape", "flap_tab"),
              ("Sensibilidade construtiva", "sensitivity_tab"), ("Túnel × XFOIL", "tunnel_tab"),
              ("Escoamento 2D", "flow_tab")]),
            ("2 · Pré-dimensionamento", "Dimensões iniciais da aeronave com o perfil escolhido.",
             [("Pré-dimensionamento", "design_tab")]),
            ("3 · Aeronave (3D)", "Geometria da aeronave e as análises que a usam, por área.",
             [("Geometria", [("Geometria", "geometry_page")]),
              ("Aerodinâmica", [("Polar e estabilidade", "aircraft_tab"), ("Polar de arrasto", "drag_tab"),
                                ("Estol", "stall_tab"), ("Hélice (esteira)", "slipstream_tab"),
                                ("Winglet / endplate", "winglet_tab")]),
              ("Estabilidade", [("Estabilidade estática", "static_page"),
                                ("Esteira × profundor", "tail_wake_tab"),
                                ("Estabilidade dinâmica", "dynamics_page")]),
              ("Controle", [("Autoridade de controle", "control_page"), ("Charneira e servos", "hinge_tab")]),
              ("Desempenho", [("Desempenho em voo", "flight_tab")]),
              ("Cargas", [("Peso e balanceamento", "wb_page"), ("Diagrama V-n", "vn_page")]),
              ("Estruturas", [("Estrutura", "structure_page")])]),
            ("4 · Missão", "Decolagem e carga útil.",
             [("Decolagem", "takeoff_page"), ("Carga útil", "mission_tab")]),
            ("5 · Validação", "CFD RANS para conferir o perfil.",
             [("CFD (OpenFOAM)", "openfoam_tab")]),
        ]

        home_frame = ttk.Frame(notebook)
        notebook.add(home_frame, text="  Início  ")
        self.home = HomePage(home_frame, self, steps, self.goto)
        self.home.pack(fill="both", expand=True)
        self.project_panel = self._project_window()
        self._locations["home"] = [(notebook, home_frame)]

        frame, sub = group("1 · Perfil (2D)")
        add(sub, frame, "selection_tab", SelectionTab(sub, self), "Seleção (TOPSIS)")
        add(sub, frame, "optimization_tab", OptimizationTab(sub, self), "Otimização")
        add(sub, frame, "editor_tab", AirfoilEditorTab(sub, self), "Editor de perfil")
        add(sub, frame, "flap_tab", FlapTab(sub, self), "Flape")
        add(sub, frame, "sensitivity_tab", SensitivityTab(sub, self), "Sensibilidade construtiva")
        add(sub, frame, "tunnel_tab", TunnelTab(sub, self), "Túnel × XFOIL")
        add(sub, frame, "flow_tab", FlowTab(sub, self), "Escoamento 2D")

        frame, sub = group("2 · Pré-dimensionamento")
        add(sub, frame, "design_tab", DesignTab(sub, self), "Pré-dimensionamento")

        frame3, sub3 = group("3 · Aeronave (3D)")
        frame4, sub4 = group("4 · Missão")
        areas = {name: area(sub3, name) for name in
                 ("Geometria", "Aerodinâmica", "Estabilidade", "Controle", "Desempenho", "Cargas", "Estruturas")}
        geo_f, geo = areas["Geometria"]
        aero_f, aero = areas["Aerodinâmica"]
        stab_f, stab = areas["Estabilidade"]
        ctrl_f, ctrl = areas["Controle"]
        perf_f, perf = areas["Desempenho"]
        load_f, load = areas["Cargas"]
        struct_f, struct = areas["Estruturas"]
        geometry = GeometryPage(geo, self)
        structure = SettingsPage(
            struct, self, "Estrutura: cargas, longarina e massa",
            "Estes parâmetros entram na análise completa da aeronave (Aerodinâmica › Polar e estabilidade). "
            "O resultado da última análise aparece abaixo e no relatório.", structure_rows,
            figures=aircraft_plots("esforcos_estruturais"))
        takeoff = SettingsPage(
            sub4, self, "Decolagem: pista, atmosfera e propulsão",
            "Estes parâmetros entram na análise completa da aeronave (Polar e estabilidade, com "
            "'carga útil' marcada) e são os mesmos da subaba Carga útil.", takeoff_rows)
        aircraft = AircraftTab(aero, self, geometry_parent=geometry.inner,
                               structure_parent=structure.inner, takeoff_parent=takeoff.inner)
        flight_note = ("Calculado pela análise de voo (Aeronave (3D) › Desempenho › Desempenho em voo), que usa "
                       "a polar 3D da análise completa. O botão roda a análise de voo.")
        run_flight = "▶  Rodar a análise de voo"
        wb_page = SettingsPage(load, self, "Peso e balanceamento", flight_note, wb_rows, source="flight_tab",
                               figures=lambda r: flight_figures(r, "peso"), run_label=run_flight)
        vn_page = SettingsPage(load, self, "Diagrama V-n", flight_note + (
            " Envelope de manobra e de rajada (FAR 23, rajadas de Pratt). Os parâmetros abaixo entram na "
            "análise de voo."), vn_rows, source="flight_tab",
            figures=lambda r: flight_figures(r, "vn"), run_label=run_flight)
        from gui.report_flow import ReportPanel, build_crosswind_controls, crosswind_rows

        crosswind_page = SettingsPage(stab, self, "Ventos laterais", (
            "Calculado pela análise completa (Aerodinâmica › Polar e estabilidade): derivadas em β (Cnβ, Clβ, "
            "Cyβ) e a derrapagem na corrida com o vento de través. Os campos abaixo são os mesmos de Decolagem "
            "e de Polar e estabilidade."), crosswind_rows, figures=aircraft_plots("derrapagem"))
        static_page = SettingsPage(stab, self, "Estabilidade estática", (
            "Calculado pela análise completa (Aerodinâmica › Polar e estabilidade): margem estática, ponto "
            "neutro, equilíbrio e derivadas látero-direcionais."), static_rows,
            figures=aircraft_plots("polar_3d", "derrapagem", "trimagem"))
        dyn_page = SettingsPage(stab, self, "Estabilidade dinâmica", flight_note + (
            " Modos: período curto, fugoide, dutch roll, espiral e rolamento, com os critérios da MIL-F-8785C "
            "como referência."), dyn_rows, source="flight_tab",
            figures=lambda r: flight_figures(r, "dinamica"), run_label=run_flight)
        ttk.Label(dyn_page.inner, wraplength=560, justify="left", text=(
            "As derivadas vêm do VLM da Geometria no CG carregado; as inércias, da página Cargas › Peso e "
            "balanceamento; a velocidade, do cruzeiro de Desempenho em voo.")).pack(anchor="w", padx=8)
        ctrl_page = SettingsPage(ctrl, self, "Autoridade de controle", flight_note, ctrl_rows, source="flight_tab",
                                 figures=lambda r: flight_figures(r, "controle"), run_label=run_flight)
        flight = FlightTab(perf, self, wb_parent=wb_page.inner, ctrl_parent=ctrl_page.inner,
                           vn_parent=vn_page.inner)

        add(geo, geo_f, "geometry_page", geometry, "Geometria")
        add(aero, aero_f, "aircraft_tab", aircraft, "Polar e estabilidade")
        add(aero, aero_f, "drag_tab", DragPolarTab(aero, self), "Polar de arrasto")
        add(aero, aero_f, "stall_tab", StallTab(aero, self), "Estol")
        add(aero, aero_f, "slipstream_tab", SlipstreamTab(aero, self), "Hélice (esteira)")
        add(aero, aero_f, "winglet_tab", WingletTab(aero, self), "Winglet / endplate")
        add(stab, stab_f, "static_page", static_page, "Estabilidade estática")
        add(stab, stab_f, "crosswind_page", crosswind_page, "Ventos laterais")
        build_crosswind_controls(crosswind_page, self)
        add(stab, stab_f, "tail_wake_tab", TailWakeTab(stab, self), "Esteira × profundor")
        add(stab, stab_f, "dynamics_page", dyn_page, "Estabilidade dinâmica")
        add(ctrl, ctrl_f, "control_page", ctrl_page, "Autoridade de controle")
        add(ctrl, ctrl_f, "hinge_tab", HingeTab(ctrl, self), "Charneira e servos")
        add(perf, perf_f, "flight_tab", flight, "Desempenho em voo")
        add(load, load_f, "wb_page", wb_page, "Peso e balanceamento")
        add(load, load_f, "vn_page", vn_page, "Diagrama V-n")
        add(struct, struct_f, "structure_page", structure, "Estrutura")

        add(sub4, frame4, "takeoff_page", takeoff, "Decolagem")
        add(sub4, frame4, "mission_tab", MissionTab(sub4, self), "Carga útil")

        frame, sub = group("5 · Validação")
        add(sub, frame, "openfoam_tab", OpenFoamTab(sub, self), "CFD (OpenFOAM)")

        frame, sub = group("Relatório")
        add(sub, frame, "report_page", ReportPanel(sub, self), "Painel do relatório")

        self.sidebar = Sidebar(body, self)
        self.sidebar.grid(row=0, column=0, sticky="ns")
        if self.report_mode.get():
            self.sidebar.set_mode("relatorio")
        else:
            self.sidebar.highlight("home")

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        from gui.widgets import install_tree_tooltips

        install_tree_tooltips(self)

        self.status = tk.StringVar(value="Pronto.")
        ttk.Label(
            self, textvariable=self.status, relief="sunken", anchor="w", padding=(8, 3)
        ).grid(row=4, column=0, sticky="ew")
        self.after(500, self._refresh_context_bar)

    def export_latex(self) -> None:
        """Relatório consolidado do projeto em LaTeX, na ordem do relatório técnico."""
        from iolayer import project_report
        from core.project import project_title

        folder = filedialog.askdirectory(title="Pasta do relatório consolidado",
                                         initialdir=prefs.last_folder("relatorio", str(Path.cwd())))
        if not folder:
            return
        prefs.remember_folder("relatorio", folder)
        try:
            from gui.report_flow import chosen_sections

            sections = project_report.collect(self, chosen_sections())
            if len(sections) <= 1:
                messagebox.showinfo("Relatório", "Nenhuma análise guardada ainda para as seções escolhidas. Rode "
                                                 "as etapas do fluxo do relatório (cada execução fica guardada) e "
                                                 "exporte de novo.")
                return
            main = project_report.write_project(
                sections, Path(folder), title=f"Relatório de aerodinâmica: {project_title(self.app_config)}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("relatório consolidado")
            messagebox.showerror("Relatório", str(exc))
            return
        self.status.set(f"Relatório consolidado: {main}. Compilando o PDF, se houver LaTeX instalado…")

        def work():
            pdf = project_report.compile_pdf(main)
            self.after(0, lambda: done(pdf))

        def done(pdf):
            extra = (f"PDF compilado: {pdf.name}." if pdf else
                     "Sem LaTeX instalado aqui (latexmk/pdflatex): compile relatorio_projeto.tex no Overleaf "
                     "ou no seu editor.")
            self.status.set(f"Relatório consolidado pronto. {extra}")
            messagebox.showinfo("Relatório consolidado", (
                f"{len(sections)} seções gravadas em\n{main.parent}\n\n{extra}\n\n"
                "Figuras e tabelas são numeradas pelo LaTeX, com sumário e listas no início. Cada seção está "
                "em secoes/ para entrar com \\input no relatório da equipe; os trechos [completar] são a "
                "discussão de engenharia."))

        import threading

        threading.Thread(target=work, daemon=True).start()

    def set_nav_mode(self, mode: str, target: str = "") -> None:
        """Troca a barra lateral entre o projeto completo e o fluxo do relatório de aerodinâmica."""
        from gui.report_flow import MODE_REPORT, REPORT_NAVIGATION

        self.report_mode.set(mode == MODE_REPORT)
        prefs.set("nav_mode", mode)
        sidebar = getattr(self, "sidebar", None)
        if sidebar is not None and sidebar.mode != mode:
            sidebar.set_mode(mode)
        if not target:
            target = REPORT_NAVIGATION[0][1][0][1] if mode == MODE_REPORT else "home"
        if target in self._locations:
            self.goto(target)

    def _report_mode_toggled(self) -> None:
        self.set_nav_mode("relatorio" if self.report_mode.get() else "projeto")

    def goto(self, attr: str, from_sidebar: bool = False) -> None:
        """Abre a página ``attr`` (ex.: ``"aircraft_tab"``) e marca-a na barra lateral."""
        for nb, child in self._locations[attr]:
            nb.select(child)
        sidebar = getattr(self, "sidebar", None)
        if sidebar is not None and not from_sidebar:
            sidebar.highlight(attr)

    # -- barra do projeto e janela de parâmetros ------------------------ #
    def _build_project_bar(self) -> None:
        """Linha fina no topo: nome do projeto, qualidade e a engrenagem dos parâmetros."""
        bar = ttk.Frame(self, padding=(8, 3))
        bar.grid(row=1, column=0, sticky="ew")
        bar.columnconfigure(1, weight=1)
        self.project_name = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.project_name, font=("", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.context_bar = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.context_bar, foreground="#666666", font=("", 9)).grid(
            row=0, column=1, sticky="w", padx=12)
        ttk.Button(bar, text="⚙  Parâmetros do projeto", command=self.show_project).grid(row=0, column=2, sticky="e")
        ttk.Separator(self, orient="horizontal").grid(row=2, column=0, sticky="ew")

    def _project_window(self) -> Any:
        """XFOIL, faixa de α e figuras: numa janela própria, aberta pela engrenagem."""
        from gui.home import ProjectPanel

        win = tk.Toplevel(self)
        win.title("Parâmetros do projeto")
        win.withdraw()
        win.protocol("WM_DELETE_WINDOW", self._close_project_window)
        panel = ProjectPanel(win)
        panel.on_solver_change = self._solver_changed
        panel.pack(fill="both", expand=True, padx=8, pady=4)
        ttk.Button(win, text="Fechar", command=self._close_project_window).pack(anchor="e", padx=10, pady=(0, 8))
        self._project_win = win
        return panel

    def _solver_changed(self, solver: str) -> None:
        """Solver principal trocado: vale já, e a seleção e a otimização acompanham."""
        self.app_config.project.solver = solver
        size = self.project_panel.model_size.get() or self.app_config.neuralfoil.model_size
        if solver == "neuralfoil":
            self.app_config.neuralfoil.model_size = size
        for attr in ("selection_tab", "optimization_tab"):
            box = getattr(getattr(self, attr, None), "evaluator", None)
            if box is not None:
                try:
                    box.load(solver, size)
                except Exception:  # noqa: BLE001
                    pass
        self.status.set("Solver principal: " + ("NeuralFoil" if solver == "neuralfoil" else "XFOIL")
                        + " (seleção e otimização acompanharam; dá para trocar na própria aba).")

    def _close_project_window(self) -> None:
        try:
            self.project_panel.apply(self.app_config)
        except Exception:  # noqa: BLE001 - campo inválido fica para a validação da aba
            pass
        self._project_win.withdraw()

    def show_project(self) -> None:
        """Abre a janela dos parâmetros do projeto (XFOIL, α, figuras)."""
        win = self._project_win
        win.deiconify()
        win.transient(self)
        win.lift()
        try:
            win.focus_force()
        except tk.TclError:
            pass

    def _current_tab(self) -> Any:
        for chain in self._locations.values():
            try:
                if len(chain) > 1 and all(str(nb.select()) == str(child) for nb, child in chain):
                    return chain[-1][1]
            except tk.TclError:
                continue
        return None

    def _refresh_context_bar(self) -> None:
        from gui.home import status_line

        try:
            self.context_bar.set(status_line(self))
        except Exception:  # noqa: BLE001 - barra informativa não pode derrubar nada
            pass
        self.after(2000, self._refresh_context_bar)

    def _toggle_dark(self, flip: bool = False) -> None:
        """Liga ou desliga o modo noturno (lembrado na próxima abertura)."""
        from gui import theme

        if flip:
            self.dark_mode.set(not self.dark_mode.get())
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            theme.set_dark(self, self.dark_mode.get())
            self._apply_menubar(self.dark_mode.get())
        finally:
            self.configure(cursor="")

    def _on_close(self) -> None:
        """Lembra janela e aba, e encerra as threads antes de fechar."""
        try:
            zoomed = self.state() == "zoomed"
            prefs.set("zoomed", zoomed)
            if not zoomed:
                prefs.set("geometry", self.geometry())
            current = self._current_attr()
            if current:
                prefs.set("last_tab", current)
        except tk.TclError:
            pass
        try:
            self.flow_tab.shutdown()
            self.design_tab.shutdown()
            self.openfoam_tab.shutdown()
        finally:
            self.destroy()

    def _tabs_for_saving(self) -> List[Any]:
        """Abas na ordem em que devem gravar seus campos.

        Vários campos são **compartilhados** entre abas — painéis do XFOIL,
        faixa de alpha, pista, atmosfera — e cada aba tem o seu próprio widget
        para eles. Ao gravar, a última aba do laço sobrescreve as anteriores,
        então a ordem decide quem vence.

        A regra adotada é a que não surpreende: **vence a aba que está à
        frente**, que é a que o usuário estava olhando quando mandou salvar.
        As demais gravam antes, na ordem normal.
        """
        tabs = self._all_tabs()
        current = self._current_tab()
        if current not in tabs:
            return tabs
        return [tab for tab in tabs if tab is not current] + [current]

    def _all_tabs(self) -> List[Any]:
        """Todas as abas, na ordem em que aparecem.

        Uma lista só, usada tanto para distribuir a configuração quanto para
        recolhê-la. Manter duas listas em paralelo foi exatamente o que fez a
        gravação esquecer as abas 4 e 5.
        """
        return [
            self.selection_tab,
            self.optimization_tab,
            self.sensitivity_tab,
            self.mission_tab,
            self.aircraft_tab,
            self.design_tab,
            self.openfoam_tab,
            self.stall_tab,
            self.tail_wake_tab,
            self.winglet_tab,
            self.flight_tab,
            self.drag_tab,
            self.slipstream_tab,
            self.hinge_tab,
            self.flap_tab,
            self.tunnel_tab,
        ]

    def _load_tabs_from_config(self) -> None:
        """Distribui a configuração atual para todas as abas."""
        self.project_panel.load(self.app_config)
        for tab in self._all_tabs():
            tab.load_from_config(self.app_config)

    # ------------------------------------------------------------------ #
    # API usada pelas abas
    # ------------------------------------------------------------------ #
    def build_config_for_tab(self, tab: Any) -> AppConfig:
        """Monta uma configuração validada a partir dos campos de uma aba.

        Args:
            tab: Aba que está iniciando a execução.

        Returns:
            Cópia da configuração com os campos da aba aplicados.

        Raises:
            ValueError: Se algum campo for inválido.
        """
        config = self.app_config.copy()
        tab.apply_to_config(config)
        config.validate()
        self.app_config = config
        return config.copy()

    def apply_mission(self, name: str) -> AppConfig:
        """Aplica uma missão à configuração global e devolve o resultado."""
        self.app_config = apply_mission(self.app_config, name)
        self.status.set(f"Missão '{name}' aplicada.")
        return self.app_config

    # ------------------------------------------------------------------ #
    # Ações de menu
    # ------------------------------------------------------------------ #
    def load_configuration(self) -> None:
        """Carrega uma configuração de arquivo."""
        path = filedialog.askopenfilename(
            title="Abrir projeto",
            initialdir=prefs.last_folder("projeto", str(Path.cwd())),
            filetypes=[("Projeto / configuração", "*.yaml *.yml *.json"), ("Todos", "*.*")],
        )
        if path:
            self.open_project(path)

    def open_project(self, path: str | Path, remember: bool = True) -> bool:
        """Abre um projeto (arquivo de configuração) e distribui para as abas."""
        try:
            config = AppConfig.load(path)
            config.validate()
        except (ConfigError, OSError) as exc:
            messagebox.showerror("Projeto", str(exc))
            return False
        self.app_config = config
        self.config_path = Path(path)
        if remember:
            self.project_path = Path(path)
            prefs.add_recent_project(path)
            prefs.remember_folder("projeto", Path(path).parent)
        self.active._cache = ("", None)
        self.active.changed_at = 0.0
        self._load_tabs_from_config()
        restored = self._restore_results(Path(path)) if remember else 0
        self._on_active_changed()
        self._update_title()
        extra = f" {restored} análise(s) salva(s) com o projeto foram restauradas." if restored else ""
        self.status.set(f"Projeto aberto: {Path(path).name}.{extra}")
        return True

    # ------------------------------------------------------------------ #
    # Análises salvas com o projeto
    # ------------------------------------------------------------------ #
    def _result_tabs(self) -> List[Any]:
        from gui.base_tab import BaseTab

        return [t for t in self._all_tabs() if isinstance(t, BaseTab)]

    def _save_results(self, project_path: Path) -> str:
        """Grava as análises feitas ao lado do projeto; devolve um texto para a barra de estado."""
        from core.results_store import results_path, save

        entries = {}
        for tab in self._result_tabs():
            try:
                entry = tab.snapshot()
            except Exception:  # noqa: BLE001
                entry = None
            if entry is not None:
                entries[tab.attr_name] = entry
        target = results_path(project_path)
        if not entries:
            return ""
        try:
            n, skipped = save(target, entries)
        except OSError as exc:
            logger.warning("Análises não salvas: %s", exc)
            return f" As análises não puderam ser salvas ({exc})."
        text = f" {n} análise(s) salva(s) junto."
        if skipped:
            names = ", ".join(getattr(getattr(self, a, None), "title_text", a) for a in skipped)
            text += f" Não deu para salvar: {names}."
        return text

    def _restore_results(self, project_path: Path) -> int:
        """Põe nas abas as análises salvas com o projeto; devolve quantas."""
        from core.results_store import load, results_path

        for tab in self._result_tabs():
            tab.clear_result()
        entries = load(results_path(project_path))
        n = 0
        for tab in self._result_tabs():
            entry = entries.get(tab.attr_name)
            if entry is None:
                continue
            try:
                tab.restore(entry)
                n += 1
            except Exception:  # noqa: BLE001 - versão diferente do código: a aba fica pendente
                logger.warning("Análise salva de %s não pôde ser restaurada.", tab.attr_name, exc_info=True)
                tab.clear_result()
        return n

    def save_project(self) -> None:
        """Salva no arquivo do projeto aberto; sem projeto, pergunta onde."""
        if self.project_path is None:
            self.save_configuration()
        else:
            self._save_to(self.project_path)

    def new_project(self) -> None:
        from gui.dialogs import ask_new_project

        config = ask_new_project(self)
        if config is None:
            return
        self.app_config = config
        self.project_path = None
        self.active._cache = ("", None)
        self._load_tabs_from_config()
        for tab in self._result_tabs():
            tab.clear_result()
        self._on_active_changed()
        self._update_title()
        self.goto("home")
        self.status.set(f"Projeto '{config.project.name}' criado. Salve com Ctrl+S. Próximo passo: "
                        "1 · Perfil (2D) › Seleção (TOPSIS).")

    def apply_quality(self, level: str) -> None:
        from core.project import QUALITY_TEXT, apply_quality

        config = self.collect_config()
        apply_quality(config, level)
        self.app_config = config
        self._load_tabs_from_config()
        self.status.set(f"Qualidade '{level}': {QUALITY_TEXT[level]}")

    def collect_config(self) -> AppConfig:
        """Configuração atual com os campos de todas as abas aplicados."""
        config = self.app_config.copy()
        for tab in self._tabs_for_saving():
            try:
                tab.apply_to_config(config)
            except ValueError:
                continue
        return config

    def save_configuration(self) -> None:
        """Salva a configuração atual (com os campos das abas aplicados)."""
        from core.project import project_title
        from iolayer.file_manager import safe_filename

        path = filedialog.asksaveasfilename(
            title="Salvar projeto como",
            defaultextension=".yaml",
            initialdir=prefs.last_folder("projeto", str(Path.cwd())),
            initialfile=safe_filename(project_title(self.app_config)) + ".yaml",
            filetypes=[("Projeto (YAML)", "*.yaml"), ("JSON", "*.json")],
        )
        if not path:
            return
        self._save_to(Path(path))

    def _save_to(self, path: Path) -> None:
        # Todas as abas, e não só as três primeiras: os valores digitados vivem
        # nos widgets até a aba ser aplicada ou executada. Deixar uma aba de
        # fora aqui salva silenciosamente os valores **antigos** daquela seção,
        # e o arquivo carrega depois exatamente esses valores antigos — o
        # sintoma é "salvei mas não carrega", quando na verdade não salvou.
        config = self.app_config.copy()
        ignored: List[str] = []
        for tab in self._tabs_for_saving():
            try:
                tab.apply_to_config(config)
            except ValueError as exc:
                ignored.append(f"{getattr(tab, 'title', type(tab).__name__)}: {exc}")
                logger.warning("Aba ignorada ao salvar a configuração: %s", exc)
        try:
            config.save(path)
        except OSError as exc:
            messagebox.showerror("Configuração", f"Não foi possível salvar: {exc}")
            return

        # A configuração gravada passa a ser a da sessão. Sem isto, o arquivo
        # teria os campos das abas e a memória do programa não, e a próxima
        # execução usaria valores diferentes dos que acabaram de ser salvos.
        self.app_config = config
        self.config_path = Path(path)
        self.project_path = Path(path)
        prefs.add_recent_project(path)
        prefs.remember_folder("projeto", Path(path).parent)
        self._update_title()
        # Redistribui o que foi gravado: campos compartilhados entre abas
        # convergem para o valor salvo, e as abas passam a mostrar exatamente o
        # que está no arquivo. Sem isto, uma aba continuaria exibindo um número
        # que o arquivo não tem.
        self._load_tabs_from_config()
        saved = self._save_results(Path(path))
        if ignored:
            messagebox.showwarning(
                "Configuração",
                "A configuração foi salva, mas estas abas não puderam ser "
                "lidas e ficaram com os valores anteriores:\n\n"
                + "\n".join(f"• {item}" for item in ignored),
            )
        self.status.set(f"Projeto salvo em {Path(path).name}.{saved}")

    # ------------------------------------------------------------------ #
    # Usabilidade: perfil ativo, modo avançado, ajuda, histórico, atalhos
    # ------------------------------------------------------------------ #
    def _finish_ui(self) -> None:
        """Passos que precisam das abas montadas: dicas, modo, última aba, ambiente."""
        from gui.advanced import AdvancedMode
        from gui.field_help import attach_all

        attach_all(self)
        from gui import compact_text

        compact_text.apply(self, not self.full_text.get())
        self._advanced = AdvancedMode(self)
        self._advanced.apply(self.advanced_mode.get())
        last = prefs.get("last_tab")
        if last and last in self._locations:
            try:
                self.goto(last)
            except tk.TclError:
                pass
        self._preflight_tick()
        if not prefs.get("env_checked"):
            prefs.set("env_checked", True)
            self.show_environment(first_run=True)

    def _full_text_toggled(self) -> None:
        from gui import compact_text

        on = bool(self.full_text.get())
        prefs.set("full_text", on)
        n = compact_text.apply(self, not on)
        self.status.set("Explicações completas nas abas." if on else
                        f"{n} explicação(ões) encurtada(s): passe o mouse no ⓘ para ler tudo.")

    def set_advanced(self, advanced: bool) -> None:
        self.advanced_mode.set(bool(advanced))
        self._advanced_toggled()

    def _advanced_toggled(self) -> None:
        on = bool(self.advanced_mode.get())
        prefs.set("advanced_mode", on)
        mode = getattr(self, "_advanced", None)
        if mode is not None:
            n = mode.apply(on)
            self.status.set("Modo avançado: todas as opções à vista." if on else
                            f"Modo básico: {n} caixa(s) de ajuste fino recolhidas (▸ = clique no título para abrir).")

    def _current_attr(self) -> str:
        current = self._current_tab()
        for attr, chain in self._locations.items():
            if chain and chain[-1][1] is current:
                return attr
        try:
            if str(self.notebook.select()) == str(self._locations["home"][0][1]):
                return "home"
        except (KeyError, tk.TclError):
            pass
        return ""

    def open_manual(self, tab: str = "") -> None:
        import webbrowser

        from core.help_doc import manual_url

        if tab == "all":
            tab = ""
        elif not tab:
            tab = self._current_attr()
        try:
            webbrowser.open(manual_url(self.app_config.runtime.outputs_dir, tab))
        except OSError as exc:
            messagebox.showerror("Manual", str(exc))

    def show_history(self) -> None:
        from gui.dialogs import HistoryWindow

        HistoryWindow(self)

    def show_environment(self, first_run: bool = False) -> None:
        from gui.dialogs import EnvironmentWindow

        EnvironmentWindow(self, first_run=first_run)

    def _bind_shortcuts(self) -> None:
        self.bind_all("<Control-n>", lambda _e: self.new_project())
        self.bind_all("<Control-o>", lambda _e: self.load_configuration())
        self.bind_all("<Control-s>", lambda _e: self.save_project())
        self.bind_all("<Control-S>", lambda _e: self.save_configuration())
        self.bind_all("<Control-H>", lambda _e: self.show_history())
        self.bind_all("<Control-m>", lambda _e: self.set_advanced(not self.advanced_mode.get()))
        self.bind_all("<Control-r>", lambda _e: self.run_current())
        self.bind_all("<Control-E>", lambda _e: self.export_latex())
        self.bind_all("<F5>", lambda _e: self.run_current())
        self.bind_all("<F1>", lambda _e: self.open_manual())
        self.bind_all("<Escape>", lambda _e: self._cancel_current(), add="+")
        for k in range(1, 6):
            self.bind_all(f"<Alt-Key-{k}>", lambda _e, k=k: self._goto_group(k))
        self.bind_all("<Alt-Key-0>", lambda _e: self.goto("home"))

    def _goto_group(self, k: int) -> None:
        from gui.sidebar import NAVIGATION, first_item

        nav = getattr(getattr(self, "sidebar", None), "navigation", NAVIGATION)
        if 1 <= k <= len(nav):
            attr = first_item(nav[k - 1][1])
            if attr in self._locations:
                self.goto(attr)

    def run_current(self) -> None:
        tab = self._current_tab()
        start = getattr(tab, "start", None)
        if callable(start) and hasattr(tab, "run_button"):
            if str(tab.run_button.cget("state")) != "disabled":
                start()
        else:
            self.status.set("Esta aba não tem execução (Ctrl+R vale nas abas com o botão Executar).")

    def _cancel_current(self) -> None:
        tab = self._current_tab()
        if hasattr(tab, "cancel_button") and str(tab.cancel_button.cget("state")) != "disabled":
            tab.cancel()

    def _shortcuts_help(self) -> None:
        messagebox.showinfo("Atalhos de teclado", (
            "Ctrl+N   novo projeto (assistente)\n"
            "Ctrl+O   abrir projeto\n"
            "Ctrl+S   salvar projeto   ·   Ctrl+Shift+S   salvar como\n"
            "Ctrl+R ou F5   rodar a aba atual   ·   Esc   cancelar\n"
            "Ctrl+Shift+H   histórico de execuções\n"
            "Ctrl+Shift+E   relatório consolidado do projeto (LaTeX)\n"
            "Ctrl+M   modo básico / avançado\n"
            "Ctrl+D   modo noturno\n"
            "F1   manual da aba atual\n"
            "Alt+0   Início   ·   Alt+1 … Alt+5   grupos 1 a 5\n\n"
            "Os campos aceitam vírgula ou ponto como separador decimal."))

    def _update_title(self) -> None:
        from core.project import project_title

        name = project_title(self.app_config, self.project_path)
        where = f" ({self.project_path.name})" if self.project_path else " (não salvo)"
        self.title(f"FoilGuard Studio · {name}{where}")
        try:
            self.project_name.set(f"{name}{where}")
        except (AttributeError, tk.TclError):
            pass

    def _preflight_tick(self) -> None:
        tab = self._current_tab()
        refresh = getattr(tab, "refresh_preflight", None)
        if callable(refresh) and not (getattr(tab, "_thread", None) and tab._thread.is_alive()):
            refresh()
        self.after(1500, self._preflight_tick)

    def _on_active_changed(self) -> None:
        """Último perfil usado/gerado: valor inicial das abas de um perfil só (só se estiverem vazias)."""
        spec = self.active.spec
        if not spec:
            return
        for attr in ("editor_tab", "flap_tab", "tunnel_tab"):
            picker = getattr(getattr(self, attr, None), "picker", None)
            if picker is not None and not picker.var.get().strip():
                picker.var.set(spec)
        editor = getattr(self, "editor_tab", None)
        if editor is not None and getattr(editor, "current", None) is None and self.active.airfoil() is not None:
            try:
                editor._load()
            except Exception:  # noqa: BLE001
                pass
        foil = self.active.airfoil()
        if foil is None:
            return
        flow = getattr(self, "flow_tab", None)
        if flow is not None and hasattr(flow, "set_airfoil") and getattr(flow, "airfoil", None) is None:
            try:
                flow.set_airfoil(foil)
                flow.profile_var.set(foil.name)
            except Exception:  # noqa: BLE001
                pass
        cfd = getattr(self, "openfoam_tab", None)
        if cfd is not None and hasattr(cfd, "airfoil") and cfd.airfoil is None:
            try:
                cfd.airfoil = foil
                cfd.profile_var.set(foil.name)
                cfd.info.set(foil.name)
            except Exception:  # noqa: BLE001
                pass

    def on_run_finished(self, tab: Any, result: Any, summary: str, numbers: dict, seconds: float) -> None:
        """Chamado por toda aba ao terminar bem: histórico, custo e oferta de perfil."""
        from core import cost
        from core.history import record

        attr = getattr(tab, "_attr_name", type(tab).__name__)
        reports = (getattr(result, "outputs", {}) or {}).get("report") or []
        started = time.time() - seconds
        outputs = getattr(result, "outputs", {}) or {}
        tables = [str(p) for files in outputs.values() if isinstance(files, (list, tuple))
                  for p in files if str(p).lower().endswith(".csv")]
        record(self.app_config, attr, getattr(tab, "title_text", attr), started, seconds, summary, numbers,
               reports[0] if reports else None, tables=tables)
        try:
            from iolayer.report_sections import store_run

            store_run(self, attr, result)
        except Exception:  # noqa: BLE001 - o relatório nunca derruba a execução
            logger.debug("seções do relatório", exc_info=True)
        estimate = getattr(tab, "_last_estimate", None)
        if estimate is not None and seconds > 5:
            raw = estimate.seconds / (self.cost_factors.get(attr) or 1.0)
            factor = cost.update_factor(self.cost_factors.get(attr), raw, seconds)
            if factor:
                self.cost_factors[attr] = factor
                prefs.set("cost_factors", self.cost_factors)
        if attr == "selection_tab":
            self.active.remember(winner_file(result), "seleção")
        elif attr == "optimization_tab":
            best = optimized_candidates(self, result)
            if best:
                self.active.remember(best[0][1], "otimização")

    def _check_xfoil(self) -> None:
        """Verifica o XFOIL em segundo plano na abertura."""
        ok, message = check_xfoil(self.app_config.xfoil.executable)
        self.status.set(message)
        if not ok:
            logger.warning(message)

    def _check_xfoil_dialog(self) -> None:
        """Verifica o XFOIL e informa o resultado ao usuário."""
        ok, message = check_xfoil(self.app_config.xfoil.executable)
        self.status.set(message)
        if ok:
            messagebox.showinfo("XFOIL", message)
        else:
            messagebox.showerror(
                "XFOIL",
                f"{message}\n\nUse 'Ferramentas → Definir caminho do XFOIL' ou "
                f"edite 'xfoil.executable' no arquivo de configuração.",
            )

    def _set_xfoil_path(self) -> None:
        """Permite escolher manualmente o executável do XFOIL."""
        path = filedialog.askopenfilename(title="Selecione o executável do XFOIL")
        if not path:
            return
        self.app_config.xfoil.executable = path
        ok, message = check_xfoil(path)
        self.status.set(message)
        messagebox.showinfo("XFOIL", message) if ok else messagebox.showerror("XFOIL", message)

    def _clear_cache(self) -> None:
        """Apaga o cache de análises."""
        from xfoil.runner import PolarCache

        cache = PolarCache(self.app_config.runtime.cache_dir, enabled=True)
        removed = cache.clear()
        self.status.set(f"{removed} arquivo(s) de cache removido(s).")
        messagebox.showinfo("Cache", f"{removed} arquivo(s) removido(s).")

    def _about(self) -> None:
        """Caixa de diálogo 'Sobre'."""
        messagebox.showinfo(
            "Sobre",
            "FoilGuard Studio\n\n"
            "União do aero_profile_tool com o FoilGuard: seleção por TOPSIS, "
            "otimização de forma, robustez construtiva, desempenho de missão, "
            "aeronave completa (VLM), escoamento 2D (painéis e LBM-LES em CPU) "
            "e pré-dimensionamento rápido, com o XFOIL como avaliador.\n\n"
            "Voltada a aeromodelos e a projetos SAE AeroDesign.",
        )


def launch(config_path: Optional[Path | str] = None) -> None:
    """Inicia a interface gráfica.

    Args:
        config_path: Configuração inicial opcional.
    """
    from gui.hidpi import enable_dpi_awareness

    enable_dpi_awareness()
    window = MainWindow(config_path)
    window.mainloop()
