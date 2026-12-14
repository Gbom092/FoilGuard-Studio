"""Janela principal da aplicação."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, List, Optional

from core.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from core.logging_setup import get_logger, setup_logging
from core.missions import apply_mission
from gui.aero_extra_tabs import DragPolarTab, HingeTab, SlipstreamTab
from gui.aircraft_interface import AircraftTab
from gui.design_interface import DesignTab
from gui.flow_interface import FlowTab
from gui.openfoam_interface import OpenFoamTab
from gui.stall_interface import StallTab
from gui.mission_interface import MissionTab
from gui.optimization_interface import OptimizationTab
from gui.selection_interface import SelectionTab
from gui.sensitivity_interface import SensitivityTab
from iolayer.file_manager import prepare_workspace
from xfoil.runner import check_xfoil

logger = get_logger(__name__)


class MainWindow(tk.Tk):
    """Janela principal com as três abas de trabalho.

    Args:
        config_path: Configuração inicial a carregar.
    """

    def __init__(self, config_path: Optional[Path | str] = None) -> None:
        super().__init__()
        self.title("FoilGuard Studio — seleção, otimização e análise de perfis")
        self.geometry("1360x880")
        self.minsize(1100, 700)

        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.app_config: AppConfig = self._load_initial_config()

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
        self.after(400, self._check_xfoil)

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
                ("command", "Carregar configuração…", self.load_configuration, None, None),
                ("command", "Salvar configuração como…", self.save_configuration, None, None),
                ("separator",),
                ("command", "Exportar relatório LaTeX…", self.export_latex, None, None),
                ("separator",),
                ("command", "Sair", self._on_close, None, None),
            ]),
            ("Ferramentas", [
                ("command", "Verificar instalação do XFOIL", self._check_xfoil_dialog, None, None),
                ("command", "Definir caminho do XFOIL…", self._set_xfoil_path, None, None),
                ("separator",),
                ("command", "Limpar cache de análises", self._clear_cache, None, None),
            ]),
            ("Exibir", [
                ("check", "Modo noturno", self._toggle_dark, "Ctrl+D", self.dark_mode),
            ]),
            ("Ajuda", [
                ("command", "Sobre", self._about, None, None),
            ]),
        ]

    @staticmethod
    def _fill_menu(menu: tk.Menu, items) -> None:
        for item in items:
            if item[0] == "separator":
                menu.add_separator()
            elif item[0] == "check":
                menu.add_checkbutton(label=item[1], command=item[2], accelerator=item[3] or "",
                                     variable=item[4])
            else:
                menu.add_command(label=item[1], command=item[2], accelerator=item[3] or "")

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
            GeometryPage, SettingsPage, TailWakeTab, WingletTab, static_rows, structure_rows, takeoff_rows,
            vn_rows,
        )
        from gui.flight_tabs import FlightTab, ctrl_rows, dyn_rows, flight_figures, wb_rows
        from gui.home import HomePage

        self.rowconfigure(2, weight=1)
        self.columnconfigure(0, weight=1)

        self.context_bar = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.context_bar, anchor="w", padding=(10, 4),
                  font=("", 9)).grid(row=1, column=0, sticky="ew")

        notebook = ttk.Notebook(self)
        self.notebook = notebook
        notebook.grid(row=2, column=0, sticky="nsew")
        self._locations = {}
        self._chains = {}

        def group(title):
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=f"  {title}  ")
            sub = ttk.Notebook(frame)
            sub.pack(fill="both", expand=True)
            self._chains[id(sub)] = [(notebook, frame)]
            return frame, sub

        def area(parent_nb, title):
            """Terceiro nível: uma área (Aerodinâmica, Estabilidade…) dentro de um grupo."""
            frame = ttk.Frame(parent_nb)
            parent_nb.add(frame, text=f"  {title}  ")
            sub = ttk.Notebook(frame)
            sub.pack(fill="both", expand=True)
            self._chains[id(sub)] = self._chains[id(parent_nb)] + [(parent_nb, frame)]
            return frame, sub

        def add(sub, frame, attr, widget, text):
            setattr(self, attr, widget)
            sub.add(widget, text=f"  {text}  ")
            self._locations[attr] = self._chains[id(sub)] + [(sub, widget)]

        steps = [
            ("1 · Perfil (2D)", "Escolha e refino do perfil com o XFOIL.",
             [("Seleção (TOPSIS)", "selection_tab"), ("Otimização", "optimization_tab"),
              ("Sensibilidade construtiva", "sensitivity_tab"), ("Escoamento 2D", "flow_tab")]),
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
        self.project_panel = self.home.project_panel
        self._locations["home"] = [(notebook, home_frame)]

        frame, sub = group("1 · Perfil (2D)")
        add(sub, frame, "selection_tab", SelectionTab(sub, self), "Seleção (TOPSIS)")
        add(sub, frame, "optimization_tab", OptimizationTab(sub, self), "Otimização")
        add(sub, frame, "sensitivity_tab", SensitivityTab(sub, self), "Sensibilidade construtiva")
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
            "O resultado da última análise aparece abaixo e no relatório.", structure_rows)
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
        static_page = SettingsPage(stab, self, "Estabilidade estática", (
            "Calculado pela análise completa (Aerodinâmica › Polar e estabilidade): margem estática, ponto "
            "neutro, equilíbrio e derivadas látero-direcionais."), static_rows)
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

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.status = tk.StringVar(value="Pronto.")
        ttk.Label(
            self, textvariable=self.status, relief="sunken", anchor="w", padding=(8, 3)
        ).grid(row=3, column=0, sticky="ew")
        self.after(500, self._refresh_context_bar)

    def export_latex(self) -> None:
        """Junta os últimos resultados de cada análise num relatório LaTeX."""
        from iolayer import latex

        folder = filedialog.askdirectory(title="Pasta do relatório LaTeX")
        if not folder:
            return
        aircraft_dir = Path(self.app_config.runtime.outputs_dir) / "aircraft"
        sections = []
        try:
            base = getattr(self.aircraft_tab, "last_result", None)
            if base is not None and getattr(base, "polar", None) is not None:
                sections += latex.aircraft_sections(base)
            stall = getattr(getattr(self.stall_tab, "last_result", None), "result", None)
            if stall is not None:
                sections.append(latex.stall_section(stall, aircraft_dir / "estol" / "figuras"))
            wake = getattr(getattr(self.tail_wake_tab, "last_result", None), "result", None)
            if wake is not None:
                sections.append(latex.tail_wake_section(wake, aircraft_dir / "esteira_profundor" / "figuras"))
            wing = getattr(getattr(self.winglet_tab, "last_result", None), "study", None)
            if wing is not None:
                sections.append(latex.winglet_section(wing, aircraft_dir / "winglet" / "figuras"))
            flight = getattr(self.flight_tab, "last_result", None)
            if flight is not None:
                sections += latex.flight_sections(flight)
            for tab, fn in ((self.drag_tab, latex.drag_polar_section),
                            (self.slipstream_tab, latex.slipstream_section),
                            (self.hinge_tab, latex.hinge_section)):
                extra = getattr(tab, "last_result", None)
                if extra is not None and getattr(extra, "result", None) is not None:
                    sections.append(fn(extra))
            if not sections:
                messagebox.showinfo("LaTeX", "Nenhuma análise rodada nesta sessão ainda.")
                return
            name = self.aircraft_tab.aircraft.name
            main = latex.write_sections(sections, Path(folder), title=f"Relatório de aerodinâmica: {name}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("exportação LaTeX")
            messagebox.showerror("LaTeX", str(exc))
            return
        messagebox.showinfo("LaTeX", f"{len(sections)} seções gravadas.\n\n{main}\n\nCada seção está em "
                                     "secoes/ para incluir com \\input no relatório da equipe.")

    def goto(self, attr: str) -> None:
        """Abre o grupo, a área e a subaba de ``attr`` (ex.: ``"aircraft_tab"``)."""
        for nb, child in self._locations[attr]:
            nb.select(child)

    def show_project(self) -> None:
        """Abre a tela de início, onde ficam os parâmetros do projeto."""
        self.goto("home")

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
        """Encerra a thread do túnel de vento antes de fechar."""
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
            title="Carregar configuração",
            filetypes=[("YAML/JSON", "*.yaml *.yml *.json"), ("Todos", "*.*")],
        )
        if not path:
            return
        try:
            self.app_config = AppConfig.load(path)
            self.app_config.validate()
        except (ConfigError, OSError) as exc:
            messagebox.showerror("Configuração", str(exc))
            return
        self.config_path = Path(path)
        self._load_tabs_from_config()
        self.status.set(f"Configuração carregada de {Path(path).name}.")

    def save_configuration(self) -> None:
        """Salva a configuração atual (com os campos das abas aplicados)."""
        path = filedialog.asksaveasfilename(
            title="Salvar configuração",
            defaultextension=".yaml",
            filetypes=[("YAML", "*.yaml"), ("JSON", "*.json")],
        )
        if not path:
            return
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
        # Redistribui o que foi gravado: campos compartilhados entre abas
        # convergem para o valor salvo, e as abas passam a mostrar exatamente o
        # que está no arquivo. Sem isto, uma aba continuaria exibindo um número
        # que o arquivo não tem.
        self._load_tabs_from_config()
        if ignored:
            messagebox.showwarning(
                "Configuração",
                "A configuração foi salva, mas estas abas não puderam ser "
                "lidas e ficaram com os valores anteriores:\n\n"
                + "\n".join(f"• {item}" for item in ignored),
            )
        self.status.set(f"Configuração salva em {Path(path).name}.")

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
    window = MainWindow(config_path)
    window.mainloop()
