"""Tempo que falta para uma análise terminar.

Uma análise passa por etapas de duração muito diferente (polares, VLM,
figuras, relatório), então "etapas prontas / total" engana. Aqui a conta usa o
**histórico**: quanto cada etapa levou nas últimas execuções da mesma página,
neste computador. O que falta é o resto da etapa atual mais as seguintes,
corrigido pelo ritmo de agora e pelo número de itens (30 perfis em vez de 10).

Sem histórico (primeira vez), só dá para estimar a etapa que conta itens, e o
resultado diz isso: ``whole`` é falso.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

#: Execuções guardadas por página.
KEEP = 4


def normal(name: str) -> str:
    """Nome da etapa sem números (``α = 12°`` e ``α = 14°`` são a mesma)."""
    return re.sub(r"\s+", " ", re.sub(r"[-+]?\d+([.,]\d+)?", "#", str(name))).strip().lower()


def clock(seconds: float) -> str:
    """``45 s``, ``2 min 05 s``, ``1 h 12 min``."""
    s = max(int(round(seconds)), 0)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def rough(seconds: float) -> str:
    """O mesmo, arredondado para uma estimativa não fingir precisão."""
    step = 1 if seconds < 10 else 5 if seconds < 120 else 15 if seconds < 600 else 60
    return clock(max(step * round(seconds / step), 1))


@dataclass
class Estimate:
    elapsed: float
    remaining: float = math.nan
    fraction: float = math.nan
    whole: bool = True                      # falso: vale só para a etapa atual


class RunClock:
    """Acompanha uma execução e estima o fim.

    Args:
        history: Execuções anteriores, da mais nova para a mais velha; cada uma
            é uma lista de ``[etapa, segundos, itens]``.
    """

    def __init__(self, history: Optional[Sequence[Sequence[Sequence]]] = None) -> None:
        self.history = [[[str(n), float(t), int(k)] for n, t, k in run] for run in (history or []) if run]
        self.stages: List[List] = [["início", 0.0, 0]]       # nome, instante de início, itens
        self.now = 0.0
        self.done = self.total = 0
        self._items_at = 0.0
        self._first = (0.0, 0)
        self._cycle = 0
        self._best = 0.0

    # -- eventos ----------------------------------------------------------- #
    def tick(self, elapsed: float) -> None:
        self.now = max(self.now, float(elapsed))

    def stage(self, name: str) -> None:
        if normal(name) == self.stages[-1][0]:
            return
        self.stages.append([normal(name), self.now, 0])
        self.done = self.total = 0
        self._cycle = 0
        self._first = (self.now, 0)

    def progress(self, done: int, total: int) -> None:
        if total <= 0:
            return
        if total != self.total or done < self.done:         # nova contagem dentro da mesma etapa
            self._cycle += 1
            self._first = (self.now, done)
        self.done, self.total = done, total
        self._items_at = self.now
        self.stages[-1][2] = max(self.stages[-1][2], total)

    def finished(self) -> List[List]:
        """Resumo desta execução para o histórico."""
        ends = [s[1] for s in self.stages[1:]] + [self.now]
        return [[n, round(max(e - t, 0.0), 2), k] for (n, t, k), e in zip(self.stages, ends)]

    # -- conta ------------------------------------------------------------- #
    def _by_items(self) -> float:
        """O que falta na contagem atual, pelo ritmo dela."""
        t0, d0 = self._first
        ran, made = self._items_at - t0, self.done - d0
        if self.total <= 0 or made < 1 or ran < 0.5:
            return math.nan
        return max(ran / made * (self.total - self.done) - (self.now - self._items_at), 0.0)

    def _match(self, run) -> Optional[int]:
        """Posição da etapa atual numa execução anterior, seguindo a ordem."""
        pos = -1
        for name, _t, _k in self.stages:
            nxt = next((i for i in range(pos + 1, len(run)) if run[i][0] == name), None)
            if nxt is not None:
                pos = nxt
        return pos if pos >= 0 and run[pos][0] == self.stages[-1][0] else None

    def _reference(self):
        """A execução anterior mais parecida com esta até aqui."""
        seen = {s[0] for s in self.stages}
        best = None
        for age, run in enumerate(self.history):
            pos = self._match(run)
            if pos is None:
                continue
            extra = len({r[0] for r in run[:pos]} - seen)      # etapas que ela teve e esta não
            key = (extra, age)
            if best is None or key < best[0]:
                best = (key, run, pos)
        return best[1:] if best else (None, 0)

    def estimate(self) -> Estimate:
        out = Estimate(self.now)
        items = self._by_items()
        run, pos = self._reference()
        if run is None:
            if math.isfinite(items):
                out.remaining, out.whole = items, False
                out.fraction = min(self.done / self.total, 0.99)
            return out
        # Ritmo de agora em relação ao da referência, pelas etapas já feitas.
        ends = [s[1] for s in self.stages[1:]]
        real = ref = 0.0
        used = 0
        for (name, start, k), end in zip(self.stages, ends):
            j = next((i for i in range(used, pos) if run[i][0] == name), None)
            if j is None:
                continue
            used = j + 1
            scale = k / run[j][2] if k and run[j][2] else 1.0
            real, ref = real + end - start, ref + run[j][1] * scale
        pace = min(max((real + 3.0) / (ref + 3.0), 0.25), 6.0)
        inside = self.now - self.stages[-1][1]
        _n, last, k_ref = run[pos]
        scale = self.total / k_ref if self.total and k_ref else 1.0
        expected = last * pace * scale
        left = expected - inside
        if math.isfinite(items) and self._cycle == 1 and self.done / self.total > 0.05:
            # A contagem da própria etapa vale mais conforme avança.
            w = min(self.done / self.total * 1.5, 1.0)
            left = w * items + (1 - w) * max(left, 0.0)
        # Passou do previsto: não promete "já acaba"; deixa uma fração do que já levou.
        left = max(left, 0.10 * inside if inside > expected else 0.0)
        out.remaining = left + pace * sum(r[1] for r in run[pos + 1:])
        whole = self.now + out.remaining
        self._best = max(self._best, min(self.now / whole, 0.99) if whole > 0 else 0.0)
        out.fraction = self._best
        return out


def expected_total(history) -> float:
    """Duração mediana das execuções guardadas [s]."""
    t = sorted(sum(float(s[1]) for s in run) for run in (history or []) if run)
    return t[len(t) // 2] if t else math.nan


def remember(store: Dict[str, List], key: str, run: List[List]) -> Dict[str, List]:
    """``store`` com esta execução na frente do histórico da página."""
    out = dict(store or {})
    out[key] = [run] + list(out.get(key) or [])[: KEEP - 1]
    return out
