r"""Sensibilidade global (índices de Sobol) a partir do lote fabricado.

O tornado mexe num defeito por vez e não enxerga interações (rugosidade junto
com degrau, por exemplo). Aqui a variância de cada métrica no lote, em que todos
os defeitos variam ao mesmo tempo, é repartida entre os defeitos:

* :math:`S_1` (primeira ordem): fração da variância explicada pelo defeito
  sozinho;
* :math:`S_T` (total): inclui as interações com os outros defeitos.
  :math:`S_T - S_1` grande = o defeito pesa junto com outro.

Com 20 a 50 amostras não dá para estimar Sobol direto. Ajusta-se um modelo
substituto quadrático (com termos cruzados) por regressão ridge, com a
regularização escolhida por validação cruzada deixa-um-fora, e os índices são
calculados no substituto pelo estimador de Saltelli/Jansen com milhares de
pontos. O :math:`Q^2` (validação cruzada) diz quanto confiar: abaixo de ~0,5 o
substituto não representa bem o lote, e o resultado é só indicativo.

As entradas do substituto são amostradas das distribuições empíricas das
próprias amostras do lote (uniforme, ou a normal medida, conforme a
configuração), cada defeito independente dos outros.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def lot_dataset(result, metric: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """``(X, y, nomes)`` das amostras do lote que convergiram."""
    rows = [o for o in result.lot if o.ok and np.isfinite(o.metrics.get(metric, np.nan))]
    if not rows:
        return np.zeros((0, 0)), np.zeros(0), []
    names = [k for k in rows[0].case.parameters]
    names = [k for k in names if all(k in o.case.parameters for o in rows)]
    X = np.array([[float(o.case.parameters[k]) for k in names] for o in rows])
    y = np.array([float(o.metrics[metric]) for o in rows])
    keep = np.ptp(X, axis=0) > 0 if len(X) else np.zeros(0, bool)
    return X[:, keep], y, [n for n, k in zip(names, keep) if k]


def _features(Z: np.ndarray) -> np.ndarray:
    n, d = Z.shape
    cols = [np.ones(n)] + [Z[:, i] for i in range(d)] + [Z[:, i] ** 2 for i in range(d)]
    cols += [Z[:, i] * Z[:, j] for i in range(d) for j in range(i + 1, d)]
    return np.column_stack(cols)


class QuadraticSurrogate:
    """Regressão ridge quadrática com escolha do λ por deixa-um-fora."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.lo, self.hi = X.min(axis=0), X.max(axis=0)
        Z = self._scale(X)
        F = _features(Z)
        self.y_mean, self.y_std = float(y.mean()), float(y.std() or 1.0)
        t = (y - self.y_mean) / self.y_std
        best = None
        penalty = np.eye(F.shape[1])
        penalty[0, 0] = 0.0  # não penaliza o termo constante
        for lam in np.logspace(-6, 2, 25):
            A = F.T @ F + lam * penalty
            try:
                Ainv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                continue
            w = Ainv @ F.T @ t
            H = np.einsum("ij,jk,ik->i", F, Ainv, F)
            resid = (t - F @ w) / np.maximum(1.0 - H, 1e-6)
            press = float(np.sum(resid ** 2))
            if best is None or press < best[0]:
                best = (press, lam, w)
        press, self.lam, self.w = best
        ss = float(np.sum((t - t.mean()) ** 2)) or 1.0
        #: Coeficiente de determinação na validação cruzada deixa-um-fora.
        self.q2 = 1.0 - press / ss

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return (X - self.lo) / np.where(self.hi > self.lo, self.hi - self.lo, 1.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _features(self._scale(np.atleast_2d(X))) @ self.w * self.y_std + self.y_mean


def _empirical_sampler(X: np.ndarray, rng: np.random.Generator):
    cols = [np.sort(X[:, j]) for j in range(X.shape[1])]

    def sample(n: int) -> np.ndarray:
        u = rng.random((n, len(cols)))
        out = np.empty_like(u)
        for j, c in enumerate(cols):
            q = np.linspace(0.0, 1.0, len(c))
            out[:, j] = np.interp(u[:, j], q, c)
        return out

    return sample


def sobol_indices(result, metric: str, n_base: int = 4096,
                  seed: int = 11, n_boot: int = 0) -> Optional[Dict[str, object]]:
    """Índices de Sobol de uma métrica no lote.

    Returns:
        ``{"names", "S1", "ST", "q2", "n"}`` ou ``None`` com amostras de menos.
    """
    X, y, names = lot_dataset(result, metric)
    if len(y) < max(8, X.shape[1] + 3) or np.ptp(y) <= 0:
        return None
    model = QuadraticSurrogate(X, y)
    rng = np.random.default_rng(seed)
    sample = _empirical_sampler(X, rng)
    A, B = sample(n_base), sample(n_base)
    fA, fB = model.predict(A), model.predict(B)
    var = float(np.var(np.concatenate([fA, fB])))
    d = X.shape[1]
    S1, ST = np.zeros(d), np.zeros(d)
    if var <= 0:
        return {"names": names, "S1": S1, "ST": ST, "q2": model.q2, "n": len(y)}
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fABi = model.predict(ABi)
        S1[i] = float(np.mean(fB * (fABi - fA)) / var)       # Saltelli (2010)
        ST[i] = float(0.5 * np.mean((fA - fABi) ** 2) / var)  # Jansen
    S1, ST = np.clip(S1, 0.0, 1.0), np.clip(ST, 0.0, 1.0)
    S1 = np.minimum(S1, ST)
    out = {"names": names, "S1": S1, "ST": ST, "q2": float(model.q2), "n": int(len(y))}
    if n_boot > 0:
        # Bootstrap: reamostra o lote, reajusta a superfície de resposta e
        # refaz o ST; o intervalo mostra quanto do índice é ruído do lote.
        brng = np.random.default_rng(seed + 1)
        sts = []
        for _ in range(int(n_boot)):
            pick = brng.integers(0, len(y), len(y))
            Xb, yb = X[pick], y[pick]
            if np.ptp(yb) <= 0:
                continue
            try:
                mb = QuadraticSurrogate(Xb, yb)
            except Exception:  # noqa: BLE001 - reamostra degenerada
                continue
            Ab, Bb = A[: n_base // 4], B[: n_base // 4]
            fAb, fBb = mb.predict(Ab), mb.predict(Bb)
            vb = float(np.var(np.concatenate([fAb, fBb])))
            if vb <= 0:
                continue
            row = np.zeros(d)
            for i in range(d):
                ABi = Ab.copy()
                ABi[:, i] = Bb[:, i]
                row[i] = 0.5 * np.mean((fAb - mb.predict(ABi)) ** 2) / vb
            sts.append(np.clip(row, 0.0, 1.0))
        if len(sts) >= 10:
            arr = np.array(sts)
            out["ST_lo"], out["ST_hi"] = np.percentile(arr, 2.5, axis=0), np.percentile(arr, 97.5, axis=0)
    return out


def sobol_table(result, metrics: Sequence[str], n_boot: int = 0) -> List[Dict[str, object]]:
    """Uma linha por defeito, com S1 e ST de cada métrica (em %), e o IC 95 % do ST por bootstrap."""
    from construction.simulator import LOT_PARAM_LABELS

    data = {m: sobol_indices(result, m, n_boot=n_boot) for m in metrics}
    names: List[str] = []
    for d in data.values():
        if d:
            names += [n for n in d["names"] if n not in names]
    rows = []
    for n in names:
        row: Dict[str, object] = {"defeito": LOT_PARAM_LABELS.get(n, n)}
        for m, d in data.items():
            if not d or n not in d["names"]:
                continue
            i = d["names"].index(n)
            row[f"{m} S1 [%]"] = round(100 * float(d["S1"][i]), 1)
            row[f"{m} ST [%]"] = round(100 * float(d["ST"][i]), 1)
            if "ST_lo" in d:
                row[f"{m} ST IC95 [%]"] = f"{100 * float(d['ST_lo'][i]):.0f}–{100 * float(d['ST_hi'][i]):.0f}"
        rows.append(row)
    return rows
