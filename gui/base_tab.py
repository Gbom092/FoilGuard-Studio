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
import queue
import threading
import time
import tkinter as tk
import traceback
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

from core.config import AppConfig
from core.logging_setup import ROOT_LOGGER_NAME, CallbackHandler, get_logger
from gui.widgets import LogPanel, ProgressPanel, ScrollableFrame
from pipelines.context import PipelineCancelled, ProgressReporter, RunContext, build_context

logger = get_logger(__name__)

#: Intervalo de drenagem da fila de eventos [ms].
POLL_INTERVAL = 120


class BaseTab(ttk.Frame):
    """Aba genérica com execução em segundo plano.

    Os parâmetros do XFOIL, a faixa de α e as opções de execução ficam no
    painel **Projeto** da tela de início (``app.project_panel``), um só para
    todas as abas; aqui fica apenas a pasta de perfis e as saídas.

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
        self.last_success_at: Optional[float] = None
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

        # Cabeçalho: título, estimativa e a ação principal, sempre à vista.
        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 2))
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text=self.title_text, font=("", 13, "bold")).grid(row=0, column=0, sticky="w")
        actions = ttk.Frame(header)
        actions.grid(row=0, column=2, sticky="e")
        self.run_button = ttk.Button(actions, text="▶  Rodar", command=self.start, style="Accent.TButton")
        self.run_button.pack(side="left", padx=(0, 4))
        self.cancel_button = ttk.Button(actions, text="■  Cancelar", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=4)
        ttk.Button(actions, text="?", width=3, command=self.open_help).pack(side="left", padx=(4, 0))
        self.preflight = tk.StringVar(value="")
        self.preflight_label = ttk.Label(header, textvariable=self.preflight, justify="left", font=("", 9),
                                         foreground="#555555", wraplength=900)
        self.preflight_label.grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 0))

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.grid(row=1, column=0, sticky="nsew", padx=8, pady=6)

        left = ScrollableFrame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=3)
        paned.add(right, weight=2)

        # Divisor: a coluna dos controles recebe a largura que os campos pedem
        # (entre 38 % e 62 % da janela); o resto vai para resultados e gráficos.
        # Se ainda faltar espaço, a coluna ganha rolagem horizontal, nunca corta.
        def place_sash(event, paned=paned, left=left):
            if event.width > 200 and not getattr(paned, "_sash_done", False):
                paned._sash_done = True

                def put():
                    need = left.required_width() + 24
                    pos = int(min(max(need, 0.38 * event.width), 0.62 * event.width))
                    paned.sashpos(0, pos)

                paned.after(50, put)

        paned.bind("<Configure>", place_sash, add="+")

        self._build_common_controls(left.inner)
        self.build_specific_controls(left.inner)
        self._build_actions(left.inner)
        self._build_monitor(right)

    def _build_common_controls(self, parent: ttk.Frame) -> None:
        """Pasta de perfis numa linha só; filtro sob demanda."""
        self.filter_var = tk.StringVar()
        folder_box = ttk.Frame(parent)
        folder_box.pack(fill="x", padx=6, pady=(4, 6))
        folder_box.columnconfigure(1, weight=1)
        ttk.Label(folder_box, text="Perfis:", font=("", 9, "bold")).grid(row=0, column=0, sticky="w", padx=(2, 6))
        self.folder_summary = tk.StringVar(value="")
        ttk.Label(folder_box, textvariable=self.folder_summary).grid(row=0, column=1, sticky="w")
        ttk.Button(folder_box, text="Alterar pasta…", command=self._choose_folder).grid(row=0, column=2, padx=2)
        self._filter_toggle = ttk.Button(folder_box, text="Filtrar…", command=self._toggle_filter)
        self._filter_toggle.grid(row=0, column=3, padx=2)
        self._filter_row = ttk.Frame(folder_box)
        ttk.Label(self._filter_row, text="Só estes (separados por vírgula; vazio = todos):",
                  font=("", 8)).pack(anchor="w")
        ttk.Entry(self._filter_row, textvariable=self.filter_var).pack(fill="x")
        self.folder_var.trace_add("write", lambda *_a: self._refresh_folder_summary())
        self.filter_var.trace_add("write", lambda *_a: self._refresh_folder_summary())
        if not self.uses_profiles:
            folder_box.pack_forget()

        # Gráficos e relatório: caixa recolhida no fim da coluna (ver _build_actions).
        self.generate_plots = tk.BooleanVar(value=True)
        self.generate_report = tk.BooleanVar(value=True)

    #: A aba lê perfis de uma pasta (mostra a linha de pasta).
    uses_profiles = True

    def _toggle_filter(self, show: Optional[bool] = None) -> None:
        visible = bool(self._filter_row.winfo_manager())
        show = (not visible) if show is None else show
        if show:
            self._filter_row.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(4, 0))
        else:
            self._filter_row.grid_remove()

    def _refresh_folder_summary(self) -> None:
        folder = (self.folder_var.get() or "").strip()
        if not folder:
            self.folder_summary.set("(nenhuma pasta)")
            return
        from core.cost import count_profiles

        wanted = self.profile_filter()
        n = count_profiles(folder, wanted)
        name = Path(folder).name or folder
        text = f"{name} · {n} perfil(is)" + (" (filtrados)" if wanted else "")
        self.folder_summary.set(text)
        if wanted and not self._filter_row.winfo_manager():
            self._toggle_filter(True)

    def _goto_project(self) -> None:
        goto = getattr(self.app, "show_project", None)
        if goto is not None:
            goto()

    def _build_actions(self, parent: ttk.Frame) -> None:
        """Gráficos e relatório numa caixa de ajuste (recolhida por padrão)."""
        box = ttk.LabelFrame(parent, text="Relatório e gráficos")
        box.pack(fill="x", padx=6, pady=(6, 10))
        ttk.Checkbutton(box, text="Gerar gráficos", variable=self.generate_plots).pack(side="left", padx=6, pady=4)
        ttk.Checkbutton(box, text="Gerar relatório", variable=self.generate_report).pack(side="left", padx=6,
                                                                                         pady=4)

    def _build_monitor(self, parent: ttk.Frame) -> None:
        """Painel de progresso, log e resultados."""
        parent.rowconfigure(3, weight=1)
        parent.columnconfigure(0, weight=1)

        self.progress = ProgressPanel(parent)
        self.progress.grid(row=0, column=0, sticky="ew", padx=6, pady=6)

        # Resultado primeiro: estado, resumo, números, lista curta e próximos passos.
        from gui.result_header import ResultHeader

        self.result_header = ResultHeader(parent, self)
        self.result_header.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))
        self.result_header.grid_remove()
        self.summary_text = tk.StringVar(value="")
        # Botão fora da tela: o "Abrir relatório" agora mora no topo do resultado.
        self.report_button = ttk.Button(parent, text="Abrir relatório", command=self.open_report)
        self.summary_report = self.report_button

        # Resultados, gráficos e log em páginas: o que acabou de sair fica à frente.
        from gui.figure_gallery import FigureGallery

        self.monitor_book = ttk.Notebook(parent)
        self.monitor_book.grid(row=3, column=0, sticky="nsew", padx=6, pady=6)
        self.results = ttk.Frame(self.monitor_book)
        self.build_results_panel(self.results)
        self._has_results = bool(self.results.winfo_children())
        if self._has_results:
            self.monitor_book.add(self.results, text="  Detalhes  ")
        self.gallery = FigureGallery(self.monitor_book)
        self.monitor_book.add(self.gallery, text="  Gráficos  ")
        log_box = ttk.Frame(self.monitor_book)
        log_box.rowconfigure(0, weight=1)
        log_box.columnconfigure(0, weight=1)
        self.log = LogPanel(log_box)
        self.log.grid(row=0, column=0, sticky="nsew")
        self.monitor_book.add(log_box, text="  Log  ")
        self._log_page = log_box

    def show_log(self) -> None:
        try:
            self.monitor_book.select(self._log_page)
        except tk.TclError:
            pass

    # Ganchos do painel de resultados (sobrescrever nas abas) ----------- #
    def next_actions(self, result: Any) -> List[Tuple[str, Any]]:
        """Botões de próximo passo: ``[(rótulo, função)]``."""
        return []

    def row_actions(self) -> List[Tuple[str, Any]]:
        """Ações sobre a linha escolhida da lista curta: ``[(rótulo, função(chave))]``."""
        return []

    def show_figures(self, result: Any) -> int:
        """Põe na aba de gráficos as figuras da última execução; devolve quantas."""
        try:
            paths = self.figures_for(result)
        except Exception:  # noqa: BLE001 - galeria nunca derruba a aba
            logger.debug("figuras da aba", exc_info=True)
            paths = []
        self.gallery.set_figures(paths)
        n = len(paths)
        self.monitor_book.tab(self.gallery, text=f"  Gráficos ({n})  " if n else "  Gráficos  ")
        return n

    def figures_for(self, result: Any) -> List[Path]:
        """Figuras de ``result``; por padrão, as declaradas e os PNGs gravados durante a execução."""
        from gui.figure_gallery import figures_of

        outputs_dir = Path(self.app.app_config.runtime.outputs_dir)
        return figures_of(result, outputs_dir, getattr(self, "_wall_started", 0.0))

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
        """Parâmetros comuns vêm do painel Projeto (um só para todas as abas)."""
        panel = getattr(self.app, "project_panel", None)
        if panel is not None:
            panel.apply(config)

    def load_from_config(self, config: AppConfig) -> None:
        """Preenche a pasta padrão a partir da configuração."""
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
        self._wall_started = time.time()
        self.result_header.show_running()
        self.log.clear()
        try:
            self.monitor_book.select(self._log_page)
        except tk.TclError:
            pass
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
            context = build_context(config, reporter, evaluator=self.evaluator_for(config))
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
            self.last_success_at = time.time()
            self._outputs = dict(getattr(event[1], "outputs", {}) or {})
            if self._outputs.get("report"):
                self.report_button.configure(state="normal")
            self.progress.stage.set("concluído")
            self.on_success(event[1])
            self._after_success(event[1])
            n = self.show_figures(event[1])
            try:
                if n:
                    self.monitor_book.select(self.gallery)
                elif self._has_results:
                    self.monitor_book.select(self.results)
            except tk.TclError:
                pass

        elif kind == "cancelled":
            self._finish()
            self.progress.stage.set("cancelado")
            messagebox.showwarning("Cancelado", f"Execução interrompida: {event[1]}")

        elif kind == "error":
            self._finish()
            self.progress.stage.set("erro")
            logger.error("Falha na execução: %s", event[1])
            self.log.append("ERROR", event[2])
            from core.error_help import friendly

            try:
                self.result_header.show_error(friendly(event[1]))
            except Exception:  # noqa: BLE001
                pass
            messagebox.showerror("Erro na execução", friendly(event[1]))

    # ------------------------------------------------------------------ #
    # Resumo, histórico, perfil ativo, custo e validação
    # ------------------------------------------------------------------ #
    #: ``True`` nas abas que sempre comparam contra o XFOIL (túnel).
    xfoil_only = False

    def evaluator_for(self, config: Any) -> str:
        """Avaliador das polares desta aba: o solver principal do projeto."""
        if self.xfoil_only:
            return "xfoil"
        solver = getattr(getattr(config, "project", None), "solver", "xfoil")
        return solver if solver in ("xfoil", "neuralfoil") else "xfoil"

    @property
    def attr_name(self) -> str:
        return getattr(self, "_attr_name", "") or type(self).__name__

    def _after_success(self, result: Any) -> None:
        """Resumo em linguagem simples, histórico, calibração do custo e oferta de perfil."""
        from core.summaries import summarize

        seconds = time.perf_counter() - self._started_at
        try:
            text, numbers = summarize(self.attr_name, result)
        except Exception:  # noqa: BLE001
            text, numbers = "Concluído.", {}
        if self._failures + len(self._failed_items):
            from core.error_help import explain

            hit = explain("XFOIL não convergiu")
            if hit and self._failed_items:
                text += f" {len(self._failed_items)} caso(s) do XFOIL falharam: {hit[1]}"
        self.summary_text.set(text)
        failures = len(self._failed_items) + len(getattr(result, "failures", []) or [])
        self._last_seconds, self._last_failures = seconds, failures
        try:
            self.result_header.show_result(result, seconds, text, failures)
        except Exception:  # noqa: BLE001 - o painel nunca derruba a aba
            logger.debug("painel de resultados", exc_info=True)
        hook = getattr(self.app, "on_run_finished", None)
        if hook is not None:
            try:
                hook(self, result, text, numbers, seconds)
            except Exception:  # noqa: BLE001 - registro auxiliar não pode derrubar a aba
                logger.debug("on_run_finished", exc_info=True)

    # ------------------------------------------------------------------ #
    # Análises salvas com o projeto
    # ------------------------------------------------------------------ #
    def snapshot(self):
        """O resultado desta aba para salvar com o projeto (``None`` se não rodou)."""
        from core.results_store import Entry

        if self.last_result is None or not self.last_success_at:
            return None
        try:
            figures = [str(p) for p in getattr(self.gallery, "_paths", [])]
        except Exception:  # noqa: BLE001
            figures = []
        return Entry(self.last_result, float(self.last_success_at), float(getattr(self, "_last_seconds", 0.0)),
                     figures, int(getattr(self, "_last_failures", 0)))

    def restore(self, entry) -> None:
        """Mostra um resultado salvo como se a aba tivesse acabado de rodar (sem registrar de novo)."""
        from core.summaries import summarize

        result = entry.result
        self._restoring = True
        try:
            self.last_result = result
            self.last_success_at = entry.when
            self._last_seconds, self._last_failures = entry.seconds, entry.failures
            self._outputs = dict(getattr(result, "outputs", {}) or {})
            if self._outputs.get("report"):
                self.report_button.configure(state="normal")
            try:
                self.on_success(result)
            except Exception:  # noqa: BLE001 - a tabela da aba não pode impedir o resto
                logger.debug("restaurar %s", self.attr_name, exc_info=True)
            try:
                text, _numbers = summarize(self.attr_name, result)
            except Exception:  # noqa: BLE001
                text = "Concluído."
            self.summary_text.set(text)
            try:
                self.result_header.show_result(result, entry.seconds, text, entry.failures)
                day = time.strftime("%d/%m/%Y %H:%M", time.localtime(entry.when))
                self.result_header.status_text.set(f"Salvo com o projeto · calculado em {day}")
            except Exception:  # noqa: BLE001
                logger.debug("painel de resultados", exc_info=True)
            paths = [Path(p) for p in entry.figures if Path(p).is_file()]
            self.gallery.set_figures(paths)
            n = len(paths)
            self.monitor_book.tab(self.gallery, text=f"  Gráficos ({n})  " if n else "  Gráficos  ")
            self.progress.stage.set("salvo com o projeto")
        finally:
            self._restoring = False

    def clear_result(self) -> None:
        """Esquece o resultado (outro projeto aberto)."""
        self.last_result = None
        self.last_success_at = None
        self._outputs = {}
        try:
            self.summary_text.set("")
            self.gallery.set_figures([])
            self.monitor_book.tab(self.gallery, text="  Gráficos  ")
            self.result_header._clear()
            self.result_header.status_text.set("")
        except Exception:  # noqa: BLE001
            pass

    def open_help(self) -> None:
        opener = getattr(self.app, "open_manual", None)
        if opener is not None:
            opener(self.attr_name)

    #: Abas cujo ``apply_to_config`` é lido a cada poucos segundos para a estimativa.
    PREFLIGHT_APPLY = ("selection_tab", "optimization_tab", "sensitivity_tab", "mission_tab")

    def preflight_text(self) -> str:
        """Avisos dos campos e estimativa de custo para a linha acima do botão Executar."""
        from gui.widgets import LabeledEntry

        bad, out_of_range = [], 0
        panel = getattr(self.app, "project_panel", None)
        if panel is not None:
            for w in panel.winfo_children():
                for e in [w] + list(w.winfo_children()):
                    if isinstance(e, LabeledEntry) and e.problem() and e.get(default=None) is None:
                        bad.append(f"{e.label_text} (Parâmetros do projeto): {e.problem()}")
        stack = [self]
        while stack:
            w = stack.pop()
            if isinstance(w, LabeledEntry):
                try:
                    visible = w.winfo_ismapped()
                except tk.TclError:
                    visible = False
                msg = w.problem() if visible else ""
                if msg and w.get(default=None) is None:
                    bad.append(f"{w.label_text}: {msg}")
                elif msg:
                    out_of_range += 1
                continue
            stack.extend(w.winfo_children())
        lines = []
        if bad:
            lines.append("⚠ Corrija antes de rodar: " + "; ".join(bad[:3]) + (" …" if len(bad) > 3 else ""))
        if out_of_range:
            lines.append(f"⚠ {out_of_range} campo(s) fora da faixa usual (passe o mouse no ⚠ ao lado do campo).")
        if self.attr_name in self.PREFLIGHT_APPLY and not bad:
            from core import cost

            config = self.app.app_config.copy()
            try:
                self.apply_to_config(config)
                config.validate()
            except Exception as exc:  # noqa: BLE001
                from core.error_help import explain

                hit = explain(str(exc))
                lines.append(f"⚠ {exc}" + (f" {hit[1]}" if hit and hit[0] != 'Algum campo tem valor inválido.'
                                            else ""))
                return "\n".join(lines)
            estimator = cost.ESTIMATORS.get(self.attr_name)
            if estimator is not None:
                n = cost.count_profiles(self.folder_var.get(), self.profile_filter()) if self.uses_profiles else 1
                factor = (getattr(self.app, "cost_factors", {}) or {}).get(self.attr_name)
                est = cost.calibrated(estimator(config, n), factor)
                self._last_estimate = est
                lines.append("Estimativa: " + est.text())
        return "\n".join(lines)

    def refresh_preflight(self) -> None:
        try:
            text = self.preflight_text()
        except Exception as exc:  # noqa: BLE001
            text = ""
            logger.debug("preflight: %s", exc)
        self.preflight.set(text)
        try:
            self.preflight_label.configure(foreground="#B35400" if text.startswith("⚠") else "")
        except tk.TclError:
            pass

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
