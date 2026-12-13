"""Janela principal da aplicação."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, List, Optional

from core.config import DEFAULT_CONFIG_PATH, AppConfig, ConfigError, load_config
from core.logging_setup import get_logger, setup_logging
from core.missions import apply_mission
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
        """Monta o notebook com as abas e a barra de status."""
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)

        notebook = ttk.Notebook(self)
        self.notebook = notebook
        notebook.grid(row=1, column=0, sticky="nsew")

        self.selection_tab = SelectionTab(notebook, self)
        self.optimization_tab = OptimizationTab(notebook, self)
        self.sensitivity_tab = SensitivityTab(notebook, self)
        self.mission_tab = MissionTab(notebook, self)
        self.aircraft_tab = AircraftTab(notebook, self)
        self.flow_tab = FlowTab(notebook, self)
        self.design_tab = DesignTab(notebook, self)
        self.openfoam_tab = OpenFoamTab(notebook, self)
        self.stall_tab = StallTab(notebook, self)

        notebook.add(self.selection_tab, text="  1 · Seleção (TOPSIS)  ")
        notebook.add(self.optimization_tab, text="  2 · Otimização  ")
        notebook.add(self.sensitivity_tab, text="  3 · Sensibilidade construtiva  ")
        notebook.add(self.mission_tab, text="  4 · Desempenho (carga útil)  ")
        notebook.add(self.aircraft_tab, text="  5 · Aeronave completa  ")
        notebook.add(self.flow_tab, text="  6 · Escoamento 2D  ")
        notebook.add(self.design_tab, text="  7 · Pré-dimensionamento  ")
        notebook.add(self.openfoam_tab, text="  8 · CFD RANS (OpenFOAM)  ")
        notebook.add(self.stall_tab, text="  9 · Progressão de estol  ")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.status = tk.StringVar(value="Pronto.")
        ttk.Label(
            self, textvariable=self.status, relief="sunken", anchor="w", padding=(8, 3)
        ).grid(row=2, column=0, sticky="ew")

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
        try:
            current = self.nametowidget(self.notebook.select())
        except (AttributeError, KeyError, tk.TclError):
            return tabs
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
        ]

    def _load_tabs_from_config(self) -> None:
        """Distribui a configuração atual para todas as abas."""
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
