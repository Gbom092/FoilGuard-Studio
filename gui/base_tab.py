"""Infraestrutura comum às abas da interface.

Concentra o que as três abas compartilham: seleção de pasta, parâmetros do
XFOIL e da faixa de alpha, execução em thread separada, progresso, log e
cancelamento.

Concorrência
------------

O trabalho pesado roda em uma ``threading.Thread`` — nunca na thread da
interface, que travaria. A comunicação de volta é feita por uma
``queue.Queue`` drenada periodicamente pelo laço de eventos do Tkinter
(``after``), porque widgets Tkinter **não** podem ser tocados de outra thread.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
import tkinter as tk
import traceback
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional

from core.config import AppConfig
from core.logging_setup import ROOT_LOGGER_NAME, CallbackHandler, get_logger
from gui.widgets import PADDING, LabeledEntry, LogPanel, ProgressPanel, ScrollableFrame
from pipelines.context import PipelineCancelled, ProgressReporter, RunContext, build_context

logger = get_logger(__name__)

#: Intervalo de drenagem da fila de eventos [ms].
POLL_INTERVAL = 120


class BaseTab(ttk.Frame):
    """Aba genérica com execução em segundo plano.

    Subclasses devem implementar :meth:`build_specific_controls` e
    :meth:`execute`.

    Args:
        master: Widget pai.
        app: Referência à janela principal (para acessar a configuração).
        title: Título exibido no topo da aba.
        input_subfolder: Subpasta padrão de entrada.
    """

    def __init__(
        self,
        master: tk.Misc,
        app: Any,
        title: str,
        input_subfolder: str,
    ) -> None:
        super().__init__(master)
        self.app = app
        self.title_text = title
        self.input_subfolder = input_subfolder

        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self._started_at = 0.0
        self._failures = 0
        self._failed_items: set = set()
        self.last_result: Any = None
        self._outputs: Dict[str, List[Path]] = {}

        self.folder_var = tk.StringVar()
        self._build()
        self._poll()

    # ------------------------------------------------------------------ #
    # Construção da interface
    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 2))
        ttk.Label(header, text=self.title_text, font=("", 12, "bold")).pack(anchor="w")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)

        left = ScrollableFrame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=3)
        paned.add(right, weight=2)

        self._build_common_controls(left.inner)
        self.build_specific_controls(left.inner)
        self._build_actions(left.inner)
        self._build_monitor(right)

    def _build_common_controls(self, parent: ttk.Frame) -> None:
        """Pasta de entrada e parâmetros do XFOIL/análise."""
        folder_box = ttk.LabelFrame(parent, text="Pasta de perfis")
        folder_box.pack(fill="x", padx=6, pady=6)
        ttk.Entry(folder_box, textvariable=self.folder_var).grid(
            row=0, column=0, sticky="ew", **PADDING
        )
        ttk.Button(folder_box, text="Selecionar pasta…", command=self._choose_folder).grid(
            row=0, column=1, **PADDING
        )
        self.filter_var = tk.StringVar()
        ttk.Label(folder_box, text="Apenas estes perfis (opcional):").grid(
            row=1, column=0, sticky="w", **PADDING
        )
        ttk.Entry(folder_box, textvariable=self.filter_var).grid(
            row=2, column=0, columnspan=2, sticky="ew", **PADDING
        )
        ttk.Label(
            folder_box,
            text="Nomes separados por vírgula. Vazio = todos os perfis da pasta.",
            foreground="#666666", font=("", 8),
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=6)
        folder_box.columnconfigure(0, weight=1)

        xfoil_box = ttk.LabelFrame(parent, text="Parâmetros do XFOIL")
        xfoil_box.pack(fill="x", padx=6, pady=6)
        grid = ttk.Frame(xfoil_box)
        grid.pack(fill="x")

        self.reynolds = LabeledEntry(grid, "Reynolds", 500000, "float")
        self.ncrit = LabeledEntry(grid, "Ncrit", 9.0, "float")
        self.panels = LabeledEntry(grid, "Painéis", 220, "int")
        self.iterations = LabeledEntry(grid, "Iterações", 500, "int")
        self.mach = LabeledEntry(grid, "Mach", 0.0, "float")
        self.timeout = LabeledEntry(grid, "Timeout [s]", 180, "float")

        for i, widget in enumerate(
            (self.reynolds, self.ncrit, self.panels, self.iterations, self.mach, self.timeout)
        ):
            widget.grid(row=i // 2, column=i % 2, sticky="ew", padx=2)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        alpha_box = ttk.LabelFrame(parent, text="Faixa de ângulo de ataque")
        alpha_box.pack(fill="x", padx=6, pady=6)
        agrid = ttk.Frame(alpha_box)
        agrid.pack(fill="x")

        self.alpha_min = LabeledEntry(agrid, "Alpha inicial [°]", -10.0, "float")
        self.alpha_max = LabeledEntry(agrid, "Alpha final [°]", 25.0, "float")
        self.alpha_step = LabeledEntry(agrid, "Passo [°]", 0.25, "float")
        self.alpha_ref_min = LabeledEntry(agrid, "Referência de [°]", 0.0, "float")
        self.alpha_ref_max = LabeledEntry(agrid, "Referência até [°]", 8.0, "float")

        for i, widget in enumerate(
            (self.alpha_min, self.alpha_max, self.alpha_step,
             self.alpha_ref_min, self.alpha_ref_max)
        ):
            widget.grid(row=i // 2, column=i % 2, sticky="ew", padx=2)

        self.stall_criterion = tk.StringVar(value="hybrid")
        ttk.Label(agrid, text="Critério de estol:").grid(row=3, column=0, sticky="w", **PADDING)
        ttk.Combobox(
            agrid, textvariable=self.stall_criterion,
            values=["cl_max", "dcl_dalpha", "hybrid"], state="readonly", width=14,
        ).grid(row=3, column=1, sticky="w", **PADDING)
        agrid.columnconfigure(0, weight=1)
        agrid.columnconfigure(1, weight=1)

        runtime_box = ttk.LabelFrame(parent, text="Execução")
        runtime_box.pack(fill="x", padx=6, pady=6)
        self.workers = LabeledEntry(
            runtime_box, "Processos paralelos", 0, "int",
            tooltip=(
                f"0 = automático: usa {max(1, (os.cpu_count() or 2) - 1)} de "
                f"{os.cpu_count() or 2} núcleos detectados"
            ),
        )
        self.workers.grid(row=0, column=0, sticky="ew")
        self.use_cache = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            runtime_box,
            text="Reaproveitar resultados quando os parâmetros forem idênticos (cache)",
            variable=self.use_cache,
        ).grid(row=1, column=0, columnspan=2, sticky="w", **PADDING)
        self.quarantine = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            runtime_box,
            text="Mover para subpasta os arquivos com erro e duplicados",
            variable=self.quarantine,
        ).grid(row=3, column=0, columnspan=2, sticky="w", **PADDING)
        ttk.Label(
            runtime_box,
            text="Vão para '_com_erro/' e '_duplicados/' dentro da pasta de perfis, "
                 "com um registro dos motivos. Nada é apagado, e eles deixam de ser "
                 "lidos nas próximas execuções.",
            foreground="#666666", font=("", 8), wraplength=460, justify="left",
        ).grid(row=4, column=0, columnspan=2, sticky="w", padx=6)

        self.generate_plots = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            runtime_box, text="Gerar gráficos", variable=self.generate_plots
        ).grid(row=5, column=0, sticky="w", **PADDING)
        self.generate_report = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            runtime_box, text="Gerar relatório HTML", variable=self.generate_report
        ).grid(row=5, column=1, sticky="w", **PADDING)
        runtime_box.columnconfigure(0, weight=1)

    def _build_actions(self, parent: ttk.Frame) -> None:
        """Botões de execução."""
        box = ttk.Frame(parent)
        box.pack(fill="x", padx=6, pady=10)
        self.run_button = ttk.Button(box, text="▶  Executar", command=self.start)
        self.run_button.pack(side="left", padx=4)
        self.cancel_button = ttk.Button(
            box, text="■  Cancelar", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=4)
        self.report_button = ttk.Button(
            box, text="Abrir relatório", command=self.open_report, state="disabled"
        )
        self.report_button.pack(side="left", padx=4)
        ttk.Button(box, text="Abrir pasta de saída", command=self.open_outputs).pack(
            side="left", padx=4
        )

    def _build_monitor(self, parent: ttk.Frame) -> None:
        """Painel de progresso, log e resultados."""
        parent.rowconfigure(2, weight=1)
        parent.columnconfigure(0, weight=1)

        self.progress = ProgressPanel(parent)
        self.progress.grid(row=0, column=0, sticky="ew", padx=6, pady=6)

        self.results = ttk.Frame(parent)
        self.results.grid(row=1, column=0, sticky="ew", padx=6)
        self.build_results_panel(self.results)

        log_box = ttk.LabelFrame(parent, text="Log de execução")
        log_box.grid(row=2, column=0, sticky="nsew", padx=6, pady=6)
        log_box.rowconfigure(0, weight=1)
        log_box.columnconfigure(0, weight=1)
        self.log = LogPanel(log_box)
        self.log.grid(row=0, column=0, sticky="nsew")

    # ------------------------------------------------------------------ #
    # Ganchos das subclasses
    # ------------------------------------------------------------------ #
    def build_specific_controls(self, parent: ttk.Frame) -> None:
        """Controles próprios da aba. Sobrescrever nas subclasses."""

    def build_results_panel(self, parent: ttk.Frame) -> None:
        """Painel de resultados. Sobrescrever nas subclasses."""

    def execute(self, context: RunContext) -> Any:
        """Executa o pipeline. Deve ser implementado pela subclasse."""
        raise NotImplementedError

    def on_success(self, result: Any) -> None:
        """Chamado na thread da interface após sucesso."""

    # ------------------------------------------------------------------ #
    # Configuração
    # ------------------------------------------------------------------ #
    def apply_common_to_config(self, config: AppConfig) -> None:
        """Transfere os campos comuns da interface para a configuração."""
        config.xfoil.reynolds = self.reynolds.get(config.xfoil.reynolds)
        config.xfoil.ncrit = self.ncrit.get(config.xfoil.ncrit)
        config.xfoil.panels = self.panels.get(config.xfoil.panels)
        config.xfoil.max_iterations = self.iterations.get(config.xfoil.max_iterations)
        config.xfoil.mach = self.mach.get(config.xfoil.mach)
        config.xfoil.timeout = self.timeout.get(config.xfoil.timeout)

        config.analysis.alpha_min = self.alpha_min.get(config.analysis.alpha_min)
        config.analysis.alpha_max = self.alpha_max.get(config.analysis.alpha_max)
        config.analysis.alpha_step = self.alpha_step.get(config.analysis.alpha_step)
        config.analysis.alpha_ref_min = self.alpha_ref_min.get(config.analysis.alpha_ref_min)
        config.analysis.alpha_ref_max = self.alpha_ref_max.get(config.analysis.alpha_ref_max)
        config.analysis.stall_criterion = self.stall_criterion.get()

        config.runtime.n_workers = self.workers.get(0) or 0
        config.runtime.use_cache = bool(self.use_cache.get())
        config.runtime.quarantine_failed = bool(self.quarantine.get())

    def load_from_config(self, config: AppConfig) -> None:
        """Preenche os campos comuns a partir da configuração."""
        self.reynolds.set(config.xfoil.reynolds)
        self.ncrit.set(config.xfoil.ncrit)
        self.panels.set(config.xfoil.panels)
        self.iterations.set(config.xfoil.max_iterations)
        self.mach.set(config.xfoil.mach)
        self.timeout.set(config.xfoil.timeout)
        self.alpha_min.set(config.analysis.alpha_min)
        self.alpha_max.set(config.analysis.alpha_max)
        self.alpha_step.set(config.analysis.alpha_step)
        self.alpha_ref_min.set(config.analysis.alpha_ref_min)
        self.alpha_ref_max.set(config.analysis.alpha_ref_max)
        self.stall_criterion.set(config.analysis.stall_criterion)
        self.workers.set(config.runtime.n_workers)
        self.use_cache.set(config.runtime.use_cache)
        self.quarantine.set(config.runtime.quarantine_failed)
        if not self.folder_var.get():
            self.folder_var.set(
                str(Path(config.runtime.inputs_dir).resolve() / self.input_subfolder)
            )

    def profile_filter(self) -> Optional[List[str]]:
        """Lista de perfis filtrados, ou ``None`` para todos."""
        text = self.filter_var.get().strip()
        if not text:
            return None
        return [item.strip() for item in text.split(",") if item.strip()]

    # ------------------------------------------------------------------ #
    # Execução
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        """Inicia a execução em segundo plano."""
        if self._thread and self._thread.is_alive():
            messagebox.showinfo("Em execução", "Já existe uma execução em andamento.")
            return

        try:
            config = self.app.build_config_for_tab(self)
        except Exception as exc:
            messagebox.showerror("Configuração inválida", str(exc))
            return

        self._cancel.clear()
        self._failures = 0
        self._failed_items = set()
        self._started_at = time.perf_counter()
        self.log.clear()
        self.progress.reset()
        self.run_button.configure(state="disabled")
        self.cancel_button.configure(state="normal", text="■  Cancelar")
        self.report_button.configure(state="disabled")

        self._thread = threading.Thread(
            target=self._worker, args=(config,), daemon=True, name="pipeline"
        )
        self._thread.start()

    def cancel(self) -> None:
        """Solicita o cancelamento da execução.

        O pedido chega até o processo do XFOIL em andamento, que é encerrado em
        menos de um décimo de segundo. O que ainda pode levar alguns instantes é
        a gravação do que já foi calculado — e não a etapa inteira.
        """
        self._cancel.set()
        self.cancel_button.configure(state="disabled", text="■  Cancelando…")
        self.progress.stage.set("cancelando…")
        self._queue.put(
            ("log", "WARNING",
             "Cancelamento solicitado: encerrando as análises em andamento.")
        )

    def _worker(self, config: AppConfig) -> None:
        """Corpo da thread de trabalho."""
        handler = CallbackHandler(
            lambda level, message: self._queue.put(("log", level, message))
        )
        # Anexa ao logger raiz da aplicação para capturar todos os módulos.
        root_logger = logging.getLogger(ROOT_LOGGER_NAME)
        root_logger.addHandler(handler)
        try:
            reporter = ProgressReporter(
                on_stage=lambda name: self._queue.put(("stage", name)),
                on_progress=lambda d, t, i, s: self._queue.put(("progress", d, t, i, s)),
                on_message=lambda text: self._queue.put(("log", "INFO", text)),
                should_cancel=self._cancel.is_set,
            )
            context = build_context(config, reporter)
            result = self.execute(context)
            self._queue.put(("done", result))
        except PipelineCancelled as exc:
            self._queue.put(("cancelled", str(exc)))
        except Exception as exc:  # noqa: BLE001 - a interface nunca deve morrer
            self._queue.put(("error", str(exc), traceback.format_exc()))
        finally:
            root_logger.removeHandler(handler)

    def _poll(self) -> None:
        """Drena a fila de eventos na thread da interface."""
        try:
            while True:
                event = self._queue.get_nowait()
                self._handle_event(event)
        except queue.Empty:
            pass

        if self._thread and self._thread.is_alive():
            self.progress.set_elapsed(time.perf_counter() - self._started_at)

        self.after(POLL_INTERVAL, self._poll)

    def _handle_event(self, event: tuple) -> None:
        """Despacha um evento vindo da thread de trabalho."""
        kind = event[0]

        if kind == "log":
            _, level, message = event
            # A falha do XFOIL é contada pelo evento de progresso (abaixo), que
            # chega também quando o perfil roda num processo paralelo, cujo
            # log não passa por aqui. Contar o log também duplicaria a falha.
            if level in ("ERROR", "CRITICAL") and "XFOIL não convergiu" not in message:
                self._failures += 1
            self.log.append(level, message)

        elif kind == "stage":
            self.progress.stage.set(event[1])

        elif kind == "progress":
            _, done, total, item, status = event
            if item and str(status).startswith("failed"):
                self._failed_items.add(item)
            self.progress.update_progress(done, total, item, status,
                                          self._failures + len(self._failed_items))

        elif kind == "done":
            self._finish()
            self.last_result = event[1]
            self._outputs = dict(getattr(event[1], "outputs", {}) or {})
            if self._outputs.get("report"):
                self.report_button.configure(state="normal")
            self.progress.stage.set("concluído")
            self.on_success(event[1])

        elif kind == "cancelled":
            self._finish()
            self.progress.stage.set("cancelado")
            messagebox.showwarning("Cancelado", f"Execução interrompida: {event[1]}")

        elif kind == "error":
            self._finish()
            self.progress.stage.set("erro")
            logger.error("Falha na execução: %s", event[1])
            self.log.append("ERROR", event[2])
            messagebox.showerror(
                "Erro na execução",
                f"{event[1]}\n\nO detalhamento completo está no log da aba.",
            )

    def _finish(self) -> None:
        """Restaura os botões ao fim da execução."""
        self.run_button.configure(state="normal")
        self.cancel_button.configure(state="disabled", text="■  Cancelar")
        self.progress.set_elapsed(time.perf_counter() - self._started_at)

    # ------------------------------------------------------------------ #
    # Utilidades
    # ------------------------------------------------------------------ #
    def _choose_folder(self) -> None:
        """Abre o seletor de pasta."""
        initial = self.folder_var.get() or str(Path.cwd())
        chosen = filedialog.askdirectory(initialdir=initial, title="Selecione a pasta de perfis")
        if chosen:
            self.folder_var.set(chosen)

    def open_report(self) -> None:
        """Abre o relatório HTML no navegador padrão."""
        reports = self._outputs.get("report") or []
        if not reports:
            messagebox.showinfo("Relatório", "Nenhum relatório foi gerado nesta execução.")
            return
        webbrowser.open(Path(reports[0]).resolve().as_uri())

    def open_outputs(self) -> None:
        """Abre a pasta de saídas no gerenciador de arquivos."""
        folder = Path(self.app.app_config.runtime.outputs_dir).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        webbrowser.open(folder.as_uri())
