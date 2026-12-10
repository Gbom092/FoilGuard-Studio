"""Túnel de vento virtual: Lattice-Boltzmann D2Q9 com LES, malha refinada, CPU ou GPU.

Herdado do FoilGuard e reescrito em torno de um motor único que roda numa
malha uniforme (o túnel interativo da aba 6) ou em **níveis aninhados**, com
resolução dobrada a cada nível em direção ao perfil (as simulações de Reynolds
alto). O mesmo código roda em três motores:

``numba``
    Kernels compilados e paralelos na CPU (padrão quando instalado).
``numpy``
    Implementação vetorizada, sem compilação. É também a referência dos
    testes.
``cupy``
    A mesma implementação vetorizada, executada na GPU NVIDIA pelo CuPy
    (``pip install cupy-cuda12x``). Os arrays ficam na placa; só os
    coeficientes e os campos para desenho voltam para a CPU.

Física
------

* **Colisão:** BGK, com uma faixa de 4 nós de colisão **regularizada**
  (Latt e Chopard 2006) junto às interfaces entre níveis, onde ela filtra os
  modos fantasmas (ruído em xadrez) criados pela reconstrução do anel. A
  regularizada em todo o domínio também está disponível, mas é experimental:
  é mais estável que o BGK numa camada de cisalhamento periódica, porém
  divergiu junto à parede nos testes com o perfil.
* **Subgrade:** Smagorinsky (a original) ou **Vreman** (2004). O Vreman se
  anula sozinho em cisalhamento puro e em escoamento laminar perto da parede,
  onde o Smagorinsky põe viscosidade turbulenta que não existe e mata a
  transição. ``auto`` usa Vreman no nível do perfil quando a malha resolve a
  camada limite e Smagorinsky caso contrário (e sempre nos níveis grossos).
* **Contorno do perfil:** reflexão interpolada de Bouzidi, com a fração ``q``
  de cruzamento da parede em cada enlace.
* **Malha refinada:** níveis aninhados com razão 2, escala convectiva
  (``u`` de rede igual em todos os níveis, ``nu`` de rede dobrando a cada
  nível fino) e acoplamento vértice-a-vértice: o nível grosso impõe o anel
  externo do fino (interpolação bilinear no espaço e linear no tempo, com a
  parte de não equilíbrio reescalada por ``tau_f/(2 tau_g)``) e o fino
  devolve o seu interior ao grosso com a escala inversa (Dupuis e Chopard
  2003; Lagrava et al. 2012).
* **Força:** troca de momento nos enlaces de Bouzidi do nível mais fino.

Limites honestos
----------------

O escoamento continua 2D. A Reynolds 10⁵ a transição na bolha laminar é
tridimensional: com malha fina e Vreman, CL, ângulo de estol e topologia da
separação ficam fisicamente coerentes, mas o CD é incerto. Para números de
projeto nesse regime, use o XFOIL ou o OpenFOAM (:mod:`flow.openfoam`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - depende do ambiente
    from numba import njit, prange

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

try:  # pragma: no cover - depende do ambiente
    import cupy as _cp

    HAS_CUPY = _cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001 - sem CuPy, sem driver ou sem placa
    _cp = None
    HAS_CUPY = False

# D2Q9: pesos, velocidades discretas e direção oposta.
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
# Reflexão especular em y (troca cy -> -cy) para as paredes de deslizamento.
MIRROR_Y = np.array([0, 1, 4, 3, 2, 8, 7, 6, 5], dtype=np.int64)
# Tensores de Hermite de 2ª ordem, Q_i = c_i c_i - cs² I.
QXX = CX * CX - 1.0 / 3.0
QYY = CY * CY - 1.0 / 3.0
QXY = (CX * CY).astype(float)

#: ``np.trapezoid`` (NumPy >= 2) com recuo para ``np.trapz``.
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

#: Constante de Smagorinsky.
C_SMAGO = 0.16
#: Constante do modelo de Vreman (``c = 2,5 Cs²`` com Cs = 0,17).
C_VREMAN = 0.07
#: ``tau`` mínimo admitido por modelo de colisão.
TAU_MIN = {"bgk": 0.5005, "regularized": 0.50002}

COLLISIONS = ("bgk", "regularized")
SGS_MODELS = ("auto", "none", "smagorinsky", "vreman")
_COLLISION_CODE = {"bgk": 0, "regularized": 1}
_SGS_CODE = {"none": 0, "smagorinsky": 1, "vreman": 2}


# --------------------------------------------------------------------------- #
# Motores de cálculo
# --------------------------------------------------------------------------- #


def available_backends() -> List[str]:
    """Motores disponíveis nesta máquina, do mais rápido ao mais lento."""
    out = []
    if HAS_CUPY:
        out.append("cupy")
    if HAS_NUMBA:
        out.append("numba")
    out.append("numpy")
    return out


def resolve_backend(name: Optional[str] = "auto") -> str:
    """Nome efetivo do motor (``auto`` escolhe o mais rápido disponível)."""
    name = (name or "auto").lower()
    if name in ("gpu", "cuda"):
        name = "cupy"
    if name == "auto":
        return available_backends()[0]
    if name == "cupy" and not HAS_CUPY:
        raise RuntimeError(
            "GPU indisponível: instale o CuPy (pip install cupy-cuda12x) e "
            "confira o driver NVIDIA"
        )
    if name == "numba" and not HAS_NUMBA:
        raise RuntimeError("numba não instalado (pip install numba)")
    if name not in ("cupy", "numba", "numpy"):
        raise ValueError(f"motor desconhecido: {name}")
    return name


def _xp(backend: str):
    return _cp if backend == "cupy" else np


def to_numpy(array: Any) -> np.ndarray:
    """Traz um array da GPU (ou não) para a CPU."""
    if hasattr(array, "get"):
        return array.get()
    return np.asarray(array)


def equilibrium(rho, ux, uy, xp=np):
    """Distribuição de equilíbrio D2Q9, formato ``(..., 9)``."""
    cx = xp.asarray(CX, dtype=float)
    cy = xp.asarray(CY, dtype=float)
    w = xp.asarray(W)
    cu = 3.0 * (ux[..., None] * cx + uy[..., None] * cy)
    usq = 1.5 * (ux ** 2 + uy ** 2)
    return rho[..., None] * w * (1.0 + cu + 0.5 * cu ** 2 - usq[..., None])


def moments(f, xp=np):
    """``rho, ux, uy`` e o tensor de não equilíbrio ``Pxx, Pxy, Pyy``."""
    cx = xp.asarray(CX, dtype=float)
    cy = xp.asarray(CY, dtype=float)
    rho = xp.maximum(f.sum(axis=-1), 1e-6)
    ux = (f * cx).sum(axis=-1) / rho
    uy = (f * cy).sum(axis=-1) / rho
    pxx = (f * (cx * cx)).sum(axis=-1) - rho * (1.0 / 3.0 + ux * ux)
    pyy = (f * (cy * cy)).sum(axis=-1) - rho * (1.0 / 3.0 + uy * uy)
    pxy = (f * (cx * cy)).sum(axis=-1) - rho * ux * uy
    return rho, ux, uy, pxx, pxy, pyy


def reconstruct(rho, ux, uy, pxx, pxy, pyy, xp=np):
    """Populações a partir de ``rho``, ``u`` e do não equilíbrio regularizado."""
    feq = equilibrium(rho, ux, uy, xp)
    w = xp.asarray(W)
    neq = 4.5 * w * (xp.asarray(QXX) * pxx[..., None] + 2.0 * xp.asarray(QXY) * pxy[..., None]
                     + xp.asarray(QYY) * pyy[..., None])
    return feq + neq


def tau_from_reynolds(
    reynolds: float, u_lattice: float, chord_cells: float, tau_min: float = TAU_MIN["bgk"]
) -> float:
    """Tempo de relaxação que produz o Reynolds pedido.

    ``Re = u c / nu`` e ``nu = (tau - 1/2)/3`` em unidades de rede.
    """
    nu = u_lattice * chord_cells / max(reynolds, 1e-9)
    return max(3.0 * nu + 0.5, tau_min)


def resolvable_reynolds(chord_cells: float, cells_in_layer: float = 8.0) -> float:
    """Reynolds até o qual a camada limite laminar tem ``cells_in_layer`` células.

    ``delta/c ≈ 5/√Re`` (Blasius no bordo de fuga).
    """
    return (chord_cells * 5.0 / cells_in_layer) ** 2


# --------------------------------------------------------------------------- #
# Enlaces de contorno (Bouzidi)
# --------------------------------------------------------------------------- #


@dataclass
class BoundaryLinks:
    """Enlaces fluido → sólido com a fração de cruzamento da parede.

    Attributes:
        y, x: Nó fluido de origem.
        i: Direção que aponta para o sólido.
        q: Fração do enlace até a parede, em ``(0, 1]``.
        yb, xb: Nó ``x - c_i`` (usado quando ``q < 1/2``).
        back_fluid: ``True`` se ``x - c_i`` é fluido; senão o enlace cai na
            reflexão simples a meio caminho.
    """

    y: np.ndarray
    x: np.ndarray
    i: np.ndarray
    q: np.ndarray
    yb: np.ndarray
    xb: np.ndarray
    back_fluid: np.ndarray

    @property
    def size(self) -> int:
        return int(self.y.size)


def _segment_hits(
    p0: np.ndarray, d: np.ndarray, ax: np.ndarray, ay: np.ndarray,
    bx: np.ndarray, by: np.ndarray,
) -> np.ndarray:
    """Menor ``t`` em ``[0, 1]`` em que ``p0 + t d`` cruza alguma aresta.

    Args:
        p0, d: Origens e direções dos enlaces, ``(K, 2)``.
        ax, ay, bx, by: Extremidades das arestas do polígono, ``(E,)``.

    Returns:
        ``(K,)`` com ``t`` ou ``nan`` quando não há cruzamento.
    """
    ex = (bx - ax)[None, :]
    ey = (by - ay)[None, :]
    dx = d[:, 0:1]
    dy = d[:, 1:2]
    denom = dx * ey - dy * ex
    wx = ax[None, :] - p0[:, 0:1]
    wy = ay[None, :] - p0[:, 1:2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wx * ey - wy * ex) / denom
        u = (wx * dy - wy * dx) / denom
    ok = (np.abs(denom) > 1e-12) & (t >= -1e-9) & (t <= 1 + 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9)
    t = np.where(ok, t, np.inf)
    best = t.min(axis=1)
    return np.where(np.isfinite(best), best, np.nan)


def build_links(
    solid: np.ndarray, outline: Tuple[np.ndarray, np.ndarray], interpolated: bool = True
) -> BoundaryLinks:
    """Monta os enlaces de contorno e as frações ``q`` de Bouzidi.

    Args:
        solid: Máscara de nós sólidos (centros de célula dentro do perfil).
        outline: Contorno ``(x, y)`` em coordenadas de malha.
        interpolated: ``False`` força ``q = 1/2`` (reflexão a meio caminho).
    """
    ny, nx = solid.shape
    fluid = ~solid
    ys: List[np.ndarray] = []
    xs: List[np.ndarray] = []
    iis: List[np.ndarray] = []
    for i in range(1, 9):
        target = np.roll(np.roll(solid, -CX[i], axis=1), -CY[i], axis=0)
        yy, xx = np.nonzero(fluid & target)
        ys.append(yy)
        xs.append(xx)
        iis.append(np.full(yy.size, i, dtype=np.int64))
    y = np.concatenate(ys).astype(np.int64)
    x = np.concatenate(xs).astype(np.int64)
    i = np.concatenate(iis)

    if interpolated and y.size:
        px = np.asarray(outline[0], float)
        py = np.asarray(outline[1], float)
        if px[0] != px[-1] or py[0] != py[-1]:
            px = np.append(px, px[0])
            py = np.append(py, py[0])
        p0 = np.column_stack([x, y]).astype(float)
        d = np.column_stack([CX[i], CY[i]]).astype(float)
        q = _segment_hits(p0, d, px[:-1], py[:-1], px[1:], py[1:])
        q = np.where(np.isfinite(q), q, 0.5)
        q = np.clip(q, 1e-3, 1.0)
    else:
        q = np.full(y.size, 0.5)

    yb = (y - CY[i]) % ny
    xb = (x - CX[i]) % nx
    back_fluid = fluid[yb, xb]
    return BoundaryLinks(y=y, x=x, i=i, q=q, yb=yb, xb=xb, back_fluid=back_fluid)




# --------------------------------------------------------------------------- #
# Núcleos vetorizados (NumPy e CuPy)
# --------------------------------------------------------------------------- #


def _vreman_xp(xp, ux, uy):
    """Viscosidade turbulenta de Vreman em unidades de rede (bordas = 0)."""

    def ddx(a):
        d = 0.5 * (xp.roll(a, -1, axis=1) - xp.roll(a, 1, axis=1))
        d[:, 0] = 0.0
        d[:, -1] = 0.0
        return d

    def ddy(a):
        d = 0.5 * (xp.roll(a, -1, axis=0) - xp.roll(a, 1, axis=0))
        d[0, :] = 0.0
        d[-1, :] = 0.0
        return d

    # alpha_ij = d u_j / d x_i
    a11, a12 = ddx(ux), ddx(uy)
    a21, a22 = ddy(ux), ddy(uy)
    b11 = a11 * a11 + a21 * a21
    b22 = a12 * a12 + a22 * a22
    b12 = a11 * a12 + a21 * a22
    big_b = xp.maximum(b11 * b22 - b12 * b12, 0.0)
    aa = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22
    return xp.where(aa > 1e-20, C_VREMAN * xp.sqrt(big_b / xp.maximum(aa, 1e-30)), 0.0)


def _collide_xp(xp, f, tau, collision, sgs, sponge, solid, reg_band=None):
    rho, ux, uy, pxx, pxy, pyy = moments(f, xp)
    feq = equilibrium(rho, ux, uy, xp)
    if sgs == "smagorinsky":
        pi_mag = xp.sqrt(pxx ** 2 + pyy ** 2 + 2.0 * pxy ** 2)
        tau_eff = 0.5 * (tau + xp.sqrt(tau ** 2 + 18.0 * C_SMAGO ** 2 * pi_mag / rho))
    elif sgs == "vreman":
        tau_eff = tau + 3.0 * _vreman_xp(xp, ux, uy)
    else:
        tau_eff = xp.full(rho.shape, tau)
    tau_eff = tau_eff + sponge
    omega = 1.0 / tau_eff
    w = xp.asarray(W)
    if collision == "bgk":
        post = f - omega[..., None] * (f - feq)
        if reg_band is not None:
            neq = 4.5 * w * (xp.asarray(QXX) * pxx[..., None] + 2.0 * xp.asarray(QXY) * pxy[..., None]
                             + xp.asarray(QYY) * pyy[..., None])
            post = xp.where(reg_band[..., None], feq + (1.0 - omega)[..., None] * neq, post)
    else:
        neq = 4.5 * w * (xp.asarray(QXX) * pxx[..., None] + 2.0 * xp.asarray(QXY) * pxy[..., None]
                         + xp.asarray(QYY) * pyy[..., None])
        post = feq + (1.0 - omega)[..., None] * neq
    if solid is not None:
        post = xp.where(solid[..., None], f, post)
    return post


def _stream_xp(xp, post):
    g = xp.empty_like(post)
    g[:, :, 0] = post[:, :, 0]
    for k in range(1, 9):
        g[:, :, k] = xp.roll(xp.roll(post[:, :, k], int(CX[k]), axis=1), int(CY[k]), axis=0)
    return g


# --------------------------------------------------------------------------- #
# Núcleos compilados (Numba)
# --------------------------------------------------------------------------- #

if HAS_NUMBA:  # pragma: no cover - exercitado só com numba presente

    @njit(cache=True, parallel=True)
    def _macro_nb(f, rho, ux, uy):
        ny, nx, _ = f.shape
        for y in prange(ny):
            for x in range(nx):
                r = 0.0
                mx = 0.0
                my = 0.0
                for i in range(9):
                    fi = f[y, x, i]
                    r += fi
                    mx += fi * CX[i]
                    my += fi * CY[i]
                if r < 1e-6:
                    r = 1e-6
                rho[y, x] = r
                ux[y, x] = mx / r
                uy[y, x] = my / r

    @njit(cache=True, parallel=True)
    def _collide_nb(f, post, rho, ux, uy, tau, collision, sgs, sponge, solid, reg_band):
        ny, nx, _ = f.shape
        for y in prange(ny):
            feq = np.empty(9)
            for x in range(nx):
                if solid[y, x]:
                    for i in range(9):
                        post[y, x, i] = f[y, x, i]
                    continue
                r = rho[y, x]
                u = ux[y, x]
                v = uy[y, x]
                usq = 1.5 * (u * u + v * v)
                sxx = 0.0
                syy = 0.0
                sxy = 0.0
                for i in range(9):
                    cu = 3.0 * (CX[i] * u + CY[i] * v)
                    feq[i] = r * W[i] * (1.0 + cu + 0.5 * cu * cu - usq)
                    fi = f[y, x, i]
                    sxx += fi * CX[i] * CX[i]
                    syy += fi * CY[i] * CY[i]
                    sxy += fi * CX[i] * CY[i]
                pxx = sxx - r * (1.0 / 3.0 + u * u)
                pyy = syy - r * (1.0 / 3.0 + v * v)
                pxy = sxy - r * u * v
                if sgs == 1:
                    pm = np.sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy)
                    te = 0.5 * (tau + np.sqrt(tau * tau + 18.0 * C_SMAGO * C_SMAGO * pm / r))
                elif sgs == 2:
                    if 0 < x < nx - 1 and 0 < y < ny - 1:
                        a11 = 0.5 * (ux[y, x + 1] - ux[y, x - 1])
                        a12 = 0.5 * (uy[y, x + 1] - uy[y, x - 1])
                        a21 = 0.5 * (ux[y + 1, x] - ux[y - 1, x])
                        a22 = 0.5 * (uy[y + 1, x] - uy[y - 1, x])
                        b11 = a11 * a11 + a21 * a21
                        b22 = a12 * a12 + a22 * a22
                        b12 = a11 * a12 + a21 * a22
                        bb = b11 * b22 - b12 * b12
                        if bb < 0.0:
                            bb = 0.0
                        aa = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22
                        nu_t = C_VREMAN * np.sqrt(bb / aa) if aa > 1e-20 else 0.0
                    else:
                        nu_t = 0.0
                    te = tau + 3.0 * nu_t
                else:
                    te = tau
                om = 1.0 / (te + sponge[y, x])
                if collision == 0 and not reg_band[y, x]:
                    for i in range(9):
                        post[y, x, i] = f[y, x, i] - om * (f[y, x, i] - feq[i])
                else:
                    for i in range(9):
                        neq = 4.5 * W[i] * (QXX[i] * pxx + 2.0 * QXY[i] * pxy + QYY[i] * pyy)
                        post[y, x, i] = feq[i] + (1.0 - om) * neq

    @njit(cache=True, parallel=True)
    def _stream_nb(post, g):
        ny, nx, _ = post.shape
        for y in prange(ny):
            for x in range(nx):
                for i in range(9):
                    g[y, x, i] = post[(y - CY[i]) % ny, (x - CX[i]) % nx, i]


# --------------------------------------------------------------------------- #
# Núcleos CUDA (CuPy RawKernel)
# --------------------------------------------------------------------------- #

#: Fonte CUDA dos mesmos núcleos do Numba, um fio por célula. O caminho
#: vetorizado do CuPy funciona, mas cria dezenas de arrays temporários por
#: passo e fica limitado pela memória da placa; fundido, cada célula é lida e
#: escrita uma vez.
_CUDA_SOURCE = r"""
__device__ __constant__ int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__device__ __constant__ int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
__device__ __constant__ double W[9] = {4.0/9, 1.0/9, 1.0/9, 1.0/9, 1.0/9,
                                       1.0/36, 1.0/36, 1.0/36, 1.0/36};

extern "C" __global__ void macro_k(const double* f, double* rho, double* ux, double* uy, const int n) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= n) return;
    const double* fc = f + 9 * c;
    double r = 0.0, mx = 0.0, my = 0.0;
    for (int i = 0; i < 9; i++) { r += fc[i]; mx += fc[i] * CX[i]; my += fc[i] * CY[i]; }
    if (r < 1e-6) r = 1e-6;
    rho[c] = r; ux[c] = mx / r; uy[c] = my / r;
}

extern "C" __global__ void collide_k(const double* f, double* post, const double* rho,
        const double* ux, const double* uy, const double tau, const int collision, const int sgs,
        const double* sponge, const bool* solid, const bool* band, const int nx, const int ny,
        const double c_smago, const double c_vreman) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= nx * ny) return;
    int y = c / nx, x = c % nx;
    const double* fc = f + 9 * c;
    double* pc = post + 9 * c;
    if (solid[c]) { for (int i = 0; i < 9; i++) pc[i] = fc[i]; return; }
    double r = rho[c], u = ux[c], v = uy[c];
    double usq = 1.5 * (u * u + v * v);
    double feq[9];
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (int i = 0; i < 9; i++) {
        double cu = 3.0 * (CX[i] * u + CY[i] * v);
        feq[i] = r * W[i] * (1.0 + cu + 0.5 * cu * cu - usq);
        sxx += fc[i] * CX[i] * CX[i]; syy += fc[i] * CY[i] * CY[i]; sxy += fc[i] * CX[i] * CY[i];
    }
    double pxx = sxx - r * (1.0 / 3.0 + u * u);
    double pyy = syy - r * (1.0 / 3.0 + v * v);
    double pxy = sxy - r * u * v;
    double te = tau;
    if (sgs == 1) {
        double pm = sqrt(pxx * pxx + pyy * pyy + 2.0 * pxy * pxy);
        te = 0.5 * (tau + sqrt(tau * tau + 18.0 * c_smago * c_smago * pm / r));
    } else if (sgs == 2) {
        double nu_t = 0.0;
        if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1) {
            double a11 = 0.5 * (ux[c + 1] - ux[c - 1]);
            double a12 = 0.5 * (uy[c + 1] - uy[c - 1]);
            double a21 = 0.5 * (ux[c + nx] - ux[c - nx]);
            double a22 = 0.5 * (uy[c + nx] - uy[c - nx]);
            double b11 = a11 * a11 + a21 * a21, b22 = a12 * a12 + a22 * a22, b12 = a11 * a12 + a21 * a22;
            double bb = b11 * b22 - b12 * b12;
            if (bb < 0.0) bb = 0.0;
            double aa = a11 * a11 + a12 * a12 + a21 * a21 + a22 * a22;
            if (aa > 1e-20) nu_t = c_vreman * sqrt(bb / aa);
        }
        te = tau + 3.0 * nu_t;
    }
    double om = 1.0 / (te + sponge[c]);
    if (collision == 0 && !band[c]) {
        for (int i = 0; i < 9; i++) pc[i] = fc[i] - om * (fc[i] - feq[i]);
    } else {
        for (int i = 0; i < 9; i++) {
            double qxx = CX[i] * CX[i] - 1.0 / 3.0, qyy = CY[i] * CY[i] - 1.0 / 3.0, qxy = CX[i] * CY[i];
            double neq = 4.5 * W[i] * (qxx * pxx + 2.0 * qxy * pxy + qyy * pyy);
            pc[i] = feq[i] + (1.0 - om) * neq;
        }
    }
}

__device__ void mom_d(const double* fc, double* m) {
    double r = 0.0, mx = 0.0, my = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (int i = 0; i < 9; i++) {
        r += fc[i]; mx += fc[i] * CX[i]; my += fc[i] * CY[i];
        sxx += fc[i] * CX[i] * CX[i]; syy += fc[i] * CY[i] * CY[i]; sxy += fc[i] * CX[i] * CY[i];
    }
    if (r < 1e-6) r = 1e-6;
    double u = mx / r, v = my / r;
    m[0] = r; m[1] = u; m[2] = v;
    m[3] = sxx - r * (1.0 / 3.0 + u * u);
    m[4] = sxy - r * u * v;
    m[5] = syy - r * (1.0 / 3.0 + v * v);
}

__device__ void rec_d(double r, double u, double v, double pxx, double pxy, double pyy, double* out) {
    double usq = 1.5 * (u * u + v * v);
    for (int i = 0; i < 9; i++) {
        double cu = 3.0 * (CX[i] * u + CY[i] * v);
        double qxx = CX[i] * CX[i] - 1.0 / 3.0, qyy = CY[i] * CY[i] - 1.0 / 3.0, qxy = CX[i] * CY[i];
        out[i] = r * W[i] * (1.0 + cu + 0.5 * cu * cu - usq)
               + 4.5 * W[i] * (qxx * pxx + 2.0 * qxy * pxy + qyy * pyy);
    }
}

// Momentos do pai interpolados (4 cantos) nos nós do anel do filho: m[6*n].
// Ordem dos momentos: rho, ux, uy, pxx, pxy, pyy.
extern "C" __global__ void ring_mom_k(const double* pf, const int* pidx, const double* w,
                                      double* m, const int n) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) return;
    double acc[6] = {0, 0, 0, 0, 0, 0}, mc[6];
    for (int c = 0; c < 4; c++) {
        mom_d(pf + 9 * (long)pidx[c * n + k], mc);
        double wc = w[c * n + k];
        for (int j = 0; j < 6; j++) acc[j] += wc * mc[j];
    }
    for (int j = 0; j < 6; j++) m[j * n + k] = acc[j];
}

extern "C" __global__ void ring_apply_k(const double* m, double* cf, const int* cidx,
                                        const double s, const int n) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) return;
    rec_d(m[k], m[n + k], m[2 * n + k], s * m[3 * n + k], s * m[4 * n + k], s * m[5 * n + k],
          cf + 9 * (long)cidx[k]);
}

extern "C" __global__ void restrict_k(const double* cf, const int* cidx, double* pf,
                                      const int* pidx, const double s, const int n) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) return;
    double mc[6];
    mom_d(cf + 9 * (long)cidx[k], mc);
    rec_d(mc[0], mc[1], mc[2], s * mc[3], s * mc[4], s * mc[5], pf + 9 * (long)pidx[k]);
}

extern "C" __global__ void mask_k(double* g, const int* idx, const int n) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) return;
    double* gc = g + 9 * (long)idx[k];
    for (int i = 0; i < 9; i++) gc[i] = W[i];
}

// Bouzidi; força por troca de momento acumulada em acc[0], acc[1].
extern "C" __global__ void bouzidi_k(const double* post, double* g, const int* src, const int* bnode,
                                     const int* li, const int* lo, const double* q, const bool* back,
                                     double* acc, const int n) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n) return;
    long a = 9 * (long)src[k];
    double fi = post[a + li[k]];
    double qq = q[k], nw;
    if (qq < 0.5 && back[k]) {
        nw = 2.0 * qq * fi + (1.0 - 2.0 * qq) * post[9 * (long)bnode[k] + li[k]];
    } else {
        double ql = qq < 0.5 ? 0.5 : qq;
        nw = fi / (2.0 * ql) + (2.0 * ql - 1.0) / (2.0 * ql) * post[a + lo[k]];
    }
    g[a + lo[k]] = nw;
    double mo = fi + nw;
    atomicAdd(acc, CX[li[k]] * mo);
    atomicAdd(acc + 1, CY[li[k]] * mo);
}

extern "C" __global__ void stream_k(const double* post, double* g, const int nx, const int ny) {
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= nx * ny) return;
    int y = c / nx, x = c % nx;
    for (int i = 0; i < 9; i++) {
        int ys = (y - CY[i] + ny) % ny, xs = (x - CX[i] + nx) % nx;
        g[9 * c + i] = post[9 * (ys * nx + xs) + i];
    }
}
"""

_CUDA_KERNELS: Optional[Dict[str, Any]] = None
#: Motivo da falha ao compilar os núcleos CUDA (vazio se compilaram).
CUDA_ERROR = ""
_CUDA_VERIFIED: Optional[bool] = None


def _cuda_kernels() -> Optional[Dict[str, Any]]:
    """Compila os núcleos CUDA (uma vez); ``None`` se não for possível."""
    global _CUDA_KERNELS
    if _CUDA_KERNELS is None and HAS_CUPY:
        try:
            mod = _cp.RawModule(code=_CUDA_SOURCE)
            _CUDA_KERNELS = {k: mod.get_function(k) for k in (
                "macro_k", "collide_k", "stream_k", "ring_mom_k", "ring_apply_k", "restrict_k",
                "mask_k", "bouzidi_k")}
        except Exception as exc:  # noqa: BLE001 - sem NVRTC, driver antigo etc.
            global CUDA_ERROR
            CUDA_ERROR = f"{type(exc).__name__}: {exc}"
            import warnings

            warnings.warn("LBM: núcleos CUDA não compilaram; usando a versão vetorizada "
                          f"(lenta). Motivo: {CUDA_ERROR}")
            _CUDA_KERNELS = {}
    return _CUDA_KERNELS or None


def _collide_stream_cuda(k, f, tau, collision, sgs, sponge, solid, band):
    cp = _cp
    ny, nx, _ = f.shape
    n = nx * ny
    f = cp.ascontiguousarray(f)
    rho = cp.empty((ny, nx))
    ux = cp.empty_like(rho)
    uy = cp.empty_like(rho)
    post = cp.empty_like(f)
    g = cp.empty_like(f)
    block = 256
    grid = ((n + block - 1) // block,)
    k["macro_k"](grid, (block,), (f, rho, ux, uy, np.int32(n)))
    k["collide_k"](grid, (block,), (
        f, post, rho, ux, uy, np.float64(tau), np.int32(_COLLISION_CODE[collision]),
        np.int32(_SGS_CODE[sgs]), cp.ascontiguousarray(sponge), cp.ascontiguousarray(solid),
        cp.ascontiguousarray(band), np.int32(nx), np.int32(ny), np.float64(C_SMAGO),
        np.float64(C_VREMAN)))
    k["stream_k"](grid, (block,), (post, g, np.int32(nx), np.int32(ny)))
    return post, g


def verify_cuda_kernels() -> bool:
    """Compara os núcleos CUDA com a versão vetorizada num caso pequeno.

    Roda uma vez por processo. Se divergirem (ou não compilarem), o motor
    ``cupy`` usa a versão vetorizada, que é a mesma testada em NumPy.
    """
    global _CUDA_VERIFIED
    if _CUDA_VERIFIED is not None:
        return _CUDA_VERIFIED
    k = _cuda_kernels()
    if k is None:
        _CUDA_VERIFIED = False
        return False
    cp = _cp
    rng = np.random.default_rng(1)
    ny, nx = 14, 17
    ux = 0.08 + 0.02 * rng.standard_normal((ny, nx))
    uy = 0.02 * rng.standard_normal((ny, nx))
    f = equilibrium(np.ones((ny, nx)), ux, uy) * (1 + 0.01 * rng.standard_normal((ny, nx, 9)))
    solid = np.zeros((ny, nx), dtype=bool)
    solid[6:8, 7:10] = True
    band = np.zeros((ny, nx), dtype=bool)
    band[:3] = True
    sponge = 0.01 * rng.random((ny, nx))
    ok = True
    for coll in COLLISIONS:
        for sgs in ("none", "smagorinsky", "vreman"):
            ref_post = _collide_xp(np, f, 0.5005, coll, sgs, sponge, solid, band)
            ref = _stream_xp(np, ref_post)
            _, g = _collide_stream_cuda(k, cp.asarray(f), 0.5005, coll, sgs, cp.asarray(sponge),
                                        cp.asarray(solid), cp.asarray(band))
            if not np.allclose(to_numpy(g), ref, atol=1e-12, rtol=1e-10):
                ok = False
    _CUDA_VERIFIED = ok
    return ok


# --------------------------------------------------------------------------- #
# Operações fundidas dos níveis (anel, moldura, máscara, Bouzidi)
# --------------------------------------------------------------------------- #


class _FlatOps:
    """Anel, moldura, máscara e Bouzidi sobre índices planos dos nós.

    É o mesmo cálculo de :meth:`LBMSolver._advance` genérico, reorganizado para
    poucos acessos por passo. Na GPU (:class:`_CudaOps`) cada operação vira um
    único núcleo CUDA: a versão genérica dispara dezenas de núcleos pequenos
    por nível, e no Windows o custo de lançamento domina. Esta versão em
    ``xp`` existe para testar a reorganização sem GPU.
    """

    def __init__(self, xp):
        self.xp = xp

    @staticmethod
    def flat(a):
        return a.reshape(-1, 9)

    def ring_mom(self, parent: "Level", child: "Level"):
        xp = self.xp
        pidx, w, _ = child.ring_flat
        F = self.flat(parent.f)
        total = None
        for c in range(4):
            m = moments(F[pidx[c]], xp)
            part = tuple(w[c] * a for a in m)
            total = part if total is None else tuple(t + q for t, q in zip(total, part))
        rho, ux, uy, pxx, pxy, pyy = total
        return xp.stack([rho, ux, uy, pxx, pxy, pyy])

    def ring_apply(self, child: "Level", parent: "Level", m) -> None:
        _, _, cidx = child.ring_flat
        s = 0.5 * child.tau / parent.tau
        self.flat(child.f)[cidx] = reconstruct(m[0], m[1], m[2], s * m[3], s * m[4], s * m[5], self.xp)

    def restrict(self, child: "Level", parent: "Level") -> None:
        pidx, cidx = child.restrict_flat
        rho, ux, uy, pxx, pxy, pyy = moments(self.flat(child.f)[cidx], self.xp)
        s = 2.0 * parent.tau / child.tau
        self.flat(parent.f)[pidx] = reconstruct(rho, ux, uy, s * pxx, s * pxy, s * pyy, self.xp)

    def mask(self, lev: "Level", g) -> None:
        self.flat(g)[lev.mask_idx] = self.xp.asarray(W)

    def bouzidi(self, solver: "LBMSolver", post, g) -> None:
        src, bnode, li, lo, q, back = solver._flinks
        if src.size == 0:
            return
        xp = self.xp
        P, G = self.flat(post), self.flat(g)
        fi = P[src, li]
        small = (q < 0.5) & back
        ql = xp.where(q < 0.5, 0.5, q)
        new = xp.where(small, 2 * q * fi + (1 - 2 * q) * P[bnode, li],
                       fi / (2 * ql) + (2 * ql - 1) / (2 * ql) * P[src, lo])
        G[src, lo] = new
        mom = fi + new
        cx = xp.asarray(CX, dtype=float)[li]
        cy = xp.asarray(CY, dtype=float)[li]
        solver._facc[0] += xp.sum(cx * mom)
        solver._facc[1] += xp.sum(cy * mom)


class _CudaOps(_FlatOps):
    """As mesmas operações, cada uma num núcleo CUDA."""

    BLOCK = 256

    def __init__(self, kernels):
        super().__init__(_cp)
        self.k = kernels

    def _grid(self, n):
        return ((n + self.BLOCK - 1) // self.BLOCK,), (self.BLOCK,)

    def ring_mom(self, parent, child):
        pidx, w, cidx = child.ring_flat
        n = int(cidx.size)
        m = _cp.empty((6, n))
        self.k["ring_mom_k"](*self._grid(n), (parent.f, pidx, w, m, np.int32(n)))
        return m

    def ring_apply(self, child, parent, m) -> None:
        _, _, cidx = child.ring_flat
        n = int(cidx.size)
        m = _cp.ascontiguousarray(m)
        self.k["ring_apply_k"](*self._grid(n), (m, child.f, cidx,
                                                 np.float64(0.5 * child.tau / parent.tau), np.int32(n)))

    def restrict(self, child, parent) -> None:
        pidx, cidx = child.restrict_flat
        n = int(cidx.size)
        self.k["restrict_k"](*self._grid(n), (child.f, cidx, parent.f, pidx,
                                               np.float64(2.0 * parent.tau / child.tau), np.int32(n)))

    def mask(self, lev, g) -> None:
        n = int(lev.mask_idx.size)
        if n:
            self.k["mask_k"](*self._grid(n), (g, lev.mask_idx, np.int32(n)))

    def bouzidi(self, solver, post, g) -> None:
        src, bnode, li, lo, q, back = solver._flinks
        n = int(src.size)
        if n:
            self.k["bouzidi_k"](*self._grid(n), (post, g, src, bnode, li, lo, q, back,
                                                  solver._facc, np.int32(n)))


_FUSED_VERIFIED: Optional[bool] = None


def verify_fused_gpu() -> bool:
    """Compara, na GPU, o passo fundido com o vetorizado num caso pequeno de 2 níveis."""
    global _FUSED_VERIFIED
    if _FUSED_VERIFIED is not None:
        return _FUSED_VERIFIED
    _FUSED_VERIFIED = False  # evita recursão enquanto testa
    try:
        t = np.linspace(0, 2 * np.pi, 81)
        x = 0.5 + 0.5 * np.cos(t)
        y = 0.06 * np.sin(t)
        runs = []
        for fused in (False, True):
            sv = LBMSolver(x, y, 5.0, 300.0, chord_cells=32, n_levels=2, backend="cupy")
            sv._use_fused(fused)
            sv.reset()
            sv.step(6)
            runs.append(([to_numpy(lev.f) for lev in sv.levels], sv._fx, sv._fy))
        (fa, xa, ya), (fb, xb, yb) = runs
        ok = all(np.allclose(a, b, atol=1e-11, rtol=1e-9) for a, b in zip(fa, fb))
        ok = ok and np.isclose(xa, xb, rtol=1e-8, atol=1e-12) and np.isclose(ya, yb, rtol=1e-8, atol=1e-12)
        _FUSED_VERIFIED = bool(ok)
    except Exception:  # noqa: BLE001
        _FUSED_VERIFIED = False
    return _FUSED_VERIFIED


# --------------------------------------------------------------------------- #
# Média por períodos
# --------------------------------------------------------------------------- #


def _upward_crossings(signal: np.ndarray, band: float) -> np.ndarray:
    """Cruzamentos ascendentes por zero com histerese.

    Um cruzamento só conta depois que o sinal desceu abaixo de ``-band``:
    oscilações de alta frequência em torno de zero (ruído acústico do
    arranque) não viram ciclos falsos.
    """
    crossings: List[int] = []
    armed = False
    for k in range(1, signal.size):
        if signal[k] < -band:
            armed = True
        elif armed and signal[k - 1] < 0 <= signal[k]:
            crossings.append(k)
            armed = False
    return np.asarray(crossings, dtype=np.int64)


def periodic_average(
    times: Sequence[float],
    cl: Sequence[float],
    cd: Sequence[float],
    n_periods: int = 3,
    tolerance: float = 0.03,
    transient: float = 3.0,
) -> Dict[str, float]:
    """Média de CL e CD sobre ciclos completos de desprendimento de vórtices.

    O sinal de CL depois do transitório é examinado: se oscila (ao menos
    ``2·n_periods + 1`` cruzamentos ascendentes pela média), a média é feita
    sobre os últimos ``n_periods`` ciclos completos, entre cruzamentos, e
    comparada com os ``n_periods`` ciclos anteriores. Se não oscila, o regime é
    estacionário e compara-se a última travessia da corda com a anterior.

    Args:
        times: Tempo em travessias da corda (``t·U/c``).
        cl, cd: Coeficientes instantâneos.
        n_periods: Ciclos usados em cada média.
        tolerance: Variação relativa máxima entre médias consecutivas.
        transient: Travessias iniciais descartadas.

    Returns:
        ``cl``, ``cd``, ``cl_amplitude``, ``strouhal`` (``f·c/U``),
        ``periods`` usados, ``change`` (variação relativa), ``converged``
        (1/0) e ``periodic`` (1/0; uma oscilação que ainda decai não conta).
    """
    t = np.asarray(times, float)
    a = np.asarray(cl, float)
    b = np.asarray(cd, float)
    out = {"cl": float("nan"), "cd": float("nan"), "cl_amplitude": float("nan"),
           "strouhal": float("nan"), "periods": 0.0, "change": float("nan"),
           "converged": 0.0, "periodic": 0.0}
    if t.size and t[-1] < transient + 1.0:
        # Corrida mais curta que o transitório: média (provisória, não
        # convergida) sobre a segunda metade, para não devolver NaN.
        half = t >= 0.5 * t[-1]
        if np.count_nonzero(half) >= 2:
            out["cl"] = float(np.mean(a[half]))
            out["cd"] = float(np.mean(b[half]))
            out["cl_amplitude"] = float(0.5 * (a[half].max() - a[half].min()))
        return out
    keep = t >= transient
    t, a, b = t[keep], a[keep], b[keep]
    if t.size < 8:
        return out

    def mean_between(i0: int, i1: int) -> Tuple[float, float]:
        tt = t[i0:i1 + 1]
        span = tt[-1] - tt[0]
        if span <= 0:
            return float(np.mean(a[i0:i1 + 1])), float(np.mean(b[i0:i1 + 1]))
        return (float(_trapz(a[i0:i1 + 1], tt) / span),
                float(_trapz(b[i0:i1 + 1], tt) / span))

    def rel(x1: float, x0: float, floor: float) -> float:
        return abs(x1 - x0) / max(abs(x1), floor)

    recent = a[t >= t[-1] - 2.0]
    centre = float(np.mean(recent))
    amplitude = float(np.ptp(recent)) / 2.0
    scale = max(abs(centre), 0.25)
    up = _upward_crossings(a - centre, 0.3 * amplitude)
    # Ruído acústico do arranque decai; desprendimento real tem amplitude
    # apreciável. Abaixo de 2% do CL (mínimo 0,005) o regime é estacionário.
    oscillating = up.size >= 2 * n_periods + 1 and amplitude > 0.02 * scale

    if oscillating:
        i_end = int(up[-1])
        i_mid = int(up[-1 - n_periods])
        i_beg = int(up[-1 - 2 * n_periods])
        # Oscilação que ainda decai é o transitório de arranque, não
        # desprendimento: compara-se o primeiro e o último ciclo dos 2n.
        first = float(np.ptp(a[i_beg:int(up[-2 * n_periods]) + 1]))
        last = float(np.ptp(a[int(up[-2]):i_end + 1]))
        if last >= 0.85 * first:
            cl1, cd1 = mean_between(i_mid, i_end)
            cl0, cd0 = mean_between(i_beg, i_mid)
            period = (t[i_end] - t[i_mid]) / n_periods
            change = max(rel(cl1, cl0, 0.1), rel(cd1, cd0, 0.01))
            out.update(cl=cl1, cd=cd1,
                       cl_amplitude=float(np.ptp(a[i_mid:i_end + 1])) / 2.0,
                       strouhal=1.0 / period if period > 0 else float("nan"),
                       periods=float(n_periods), change=change,
                       converged=float(change <= tolerance), periodic=1.0)
            return out

    # Estacionário (ou transitório ainda decaindo): última travessia da corda
    # contra a anterior, e a oscilação residual precisa ser pequena.
    t_last = t[-1]
    i1 = int(np.searchsorted(t, t_last - 1.0))
    i0 = int(np.searchsorted(t, t_last - 2.0))
    if t_last - t[0] < 2.0 or i1 - i0 < 2 or t.size - i1 < 3:
        cl1, cd1 = mean_between(max(i1, 0), t.size - 1)
        out.update(cl=cl1, cd=cd1, cl_amplitude=amplitude)
        return out
    cl1, cd1 = mean_between(i1, t.size - 1)
    cl0, cd0 = mean_between(i0, i1)
    residual = float(np.ptp(a[i1:])) / 2.0
    change = max(rel(cl1, cl0, 0.1), rel(cd1, cd0, 0.01))
    out.update(cl=cl1, cd=cd1, cl_amplitude=residual, change=change,
               converged=float(change <= tolerance and residual <= 0.05 * scale))
    return out




# --------------------------------------------------------------------------- #
# Malha em níveis
# --------------------------------------------------------------------------- #

#: Caixas padrão dos níveis, em cordas, com o bordo de ataque na origem e o
#: perfil girando em torno de c/4. A primeira é o domínio inteiro; a última,
#: a do nível mais fino, cobre o perfil até ±22° de ângulo de ataque.
DOMAIN_BOX = (-2.5, 5.0, -2.0, 2.0)
FINEST_BOX = (-0.18, 1.25, -0.34, 0.34)

#: Configurações prontas de refinamento: (células na corda no nível fino, níveis).
REFINEMENT_PRESETS: Dict[str, Tuple[int, int]] = {
    "rapida": (256, 3),
    "media": (512, 4),
    "fina": (1024, 5),
}


def level_boxes(n_levels: int, domain: Sequence[float] = DOMAIN_BOX,
                finest: Sequence[float] = FINEST_BOX) -> List[Tuple[float, float, float, float]]:
    """Caixas dos níveis, interpoladas geometricamente do domínio ao nível fino."""
    if n_levels <= 1:
        return [tuple(domain)]
    boxes = []
    for k in range(n_levels):
        # Expoente < 1: as caixas encolhem mais rápido perto do domínio, e os
        # níveis intermediários não ficam mais caros que o fino.
        t = (k / (n_levels - 1)) ** 0.6
        # Interpolação geométrica das distâncias ao perfil (centro em x=0,5).
        def mix(a: float, b: float, ref: float) -> float:
            da, db = abs(a - ref), abs(b - ref)
            return ref + math.copysign(da * (db / da) ** t, a - ref)
        boxes.append((
            mix(domain[0], finest[0], 0.5), mix(domain[1], finest[1], 0.5),
            mix(domain[2], finest[2], 0.0), mix(domain[3], finest[3], 0.0),
        ))
    return boxes


@dataclass
class Level:
    """Um nível da malha.

    Attributes:
        index: 0 = mais grosso.
        nx, ny: Nós.
        h: Espaçamento em células do nível mais fino.
        x0, y0: Posição do nó (0, 0) em células do nível mais fino.
        tau: Tempo de relaxação base.
        box: Índices ``(I0, I1, J0, J1)`` deste nível dentro do pai.
    """

    index: int
    nx: int
    ny: int
    h: int
    x0: float
    y0: float
    tau: float = 0.5
    box: Optional[Tuple[int, int, int, int]] = None
    f: Any = None
    sponge: Any = None
    solid: Any = None
    ring: Any = None           # índices e pesos do anel (preenchido pelo solver)
    frozen: Any = None         # interior do filho: congelado em repouso
    mask: Any = None           # frozen | sólido (xp)
    mask_np: Any = None        # idem, NumPy (motor numba)
    restrict: Any = None       # moldura devolvida pelo filho
    reg_band: Any = None       # faixa junto ao anel com colisão regularizada (xp)
    reg_band_np: Any = None
    ring_flat: Any = None      # (índices planos dos 4 cantos no pai, pesos, nós do anel)
    restrict_flat: Any = None  # (nós do pai, nós do filho)
    mask_idx: Any = None       # nós planos da máscara


class LBMSolver:
    """Túnel de vento LBM em torno de um perfil, uniforme ou com níveis aninhados.

    Args:
        x, y: Contorno do perfil (corda unitária).
        alpha_deg: Ângulo de ataque [graus].
        reynolds: Reynolds baseado na corda.
        chord_cells: Células na corda no nível mais fino.
        n_levels: Número de níveis (1 = malha uniforme).
        boxes: Caixas dos níveis em cordas; padrão :func:`level_boxes`.
        u_lattice: Velocidade de entrada em unidades de rede.
        collision: ``bgk`` (padrão) ou ``regularized`` (experimental: mais
            estável que o BGK em malha uniforme, mas divergiu em alguns testes
            com níveis aninhados).
        sgs: ``auto`` (padrão), ``none``, ``smagorinsky`` ou ``vreman``.
        backend: ``auto``, ``numba``, ``numpy`` ou ``cupy``.
        interpolated: Contorno de Bouzidi (``False`` = meio caminho).
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        alpha_deg: float = 0.0,
        reynolds: float = 2000.0,
        chord_cells: int = 256,
        n_levels: int = 2,
        boxes: Optional[Sequence[Sequence[float]]] = None,
        u_lattice: float = 0.08,
        collision: str = "bgk",
        sgs: str = "auto",
        backend: Optional[str] = "auto",
        interpolated: bool = True,
        sponge_fraction: float = 0.12,
        sponge_strength: float = 0.4,
        ramp_flow_times: float = 0.0,
        potential_start: bool = True,
    ) -> None:
        if collision not in COLLISIONS:
            raise ValueError(f"colisão desconhecida: {collision}")
        if sgs not in SGS_MODELS:
            raise ValueError(f"modelo de subgrade desconhecido: {sgs}")
        self.backend = resolve_backend(backend)
        self.xp = _xp(self.backend)
        # Na GPU: núcleos CUDA fundidos se passarem na autoverificação;
        # senão, a versão vetorizada (mais lenta, mas a mesma do NumPy).
        self._cuda_ok = self.backend == "cupy" and verify_cuda_kernels()
        self._ops: Optional[_FlatOps] = None
        self.collision = collision
        self.sgs_requested = sgs
        self.sgs = sgs
        self.interpolated = bool(interpolated)
        self.u_in = float(u_lattice)
        self.chord_cells = float(chord_cells)
        self.n_levels = int(n_levels)
        self._sponge_fraction = sponge_fraction
        self._sponge_strength = sponge_strength
        xs = np.asarray(x, float)
        ys = np.asarray(y, float)
        span = xs.max() - xs.min()
        self._x0 = (xs - xs.min()) / (span if span > 0 else 1.0)
        self._y0 = ys / (span if span > 0 else 1.0)
        self.reynolds = float(reynolds)
        self.ramp_flow_times = max(float(ramp_flow_times), 0.0)
        self.potential_start = bool(potential_start)
        self.steps_done = 0
        self._coarse_clock = 0
        self.history: List[Tuple[float, float, float]] = []
        self._fx = 0.0
        self._fy = 0.0
        self.boxes = [tuple(b) for b in (boxes or level_boxes(self.n_levels))]
        if len(self.boxes) != self.n_levels:
            raise ValueError("uma caixa por nível")
        self._build_levels()
        self.set_reynolds(self.reynolds)
        self.alpha = 0.0
        self.set_alpha(alpha_deg)
        self.reset()
        # Na GPU, anel/moldura/máscara/Bouzidi também em núcleos CUDA, se o
        # passo fundido bater com o vetorizado (autoverificação, uma vez).
        if self._cuda_ok and verify_fused_gpu():
            self._use_fused(True)

    # ------------------------------------------------------------------ #
    # Construção
    # ------------------------------------------------------------------ #
    @property
    def finest(self) -> Level:
        return self.levels[-1]

    def _build_levels(self) -> None:
        L = self.n_levels - 1
        c = self.chord_cells
        self.levels: List[Level] = []
        b0 = self.boxes[0]
        h0 = 2 ** L
        nx0 = int(math.ceil((b0[1] - b0[0]) * c / h0 - 1e-9)) + 1
        ny0 = int(math.ceil((b0[3] - b0[2]) * c / h0 - 1e-9)) + 1
        if nx0 < 40 or ny0 < 20:
            raise ValueError("malha muito pequena (mínimo 40 x 20 no nível grosso)")
        self.levels.append(Level(0, nx0, ny0, h0, b0[0] * c, b0[2] * c))
        for k in range(1, self.n_levels):
            p = self.levels[-1]
            b = self.boxes[k]
            i0 = int(math.floor((b[0] * c - p.x0) / p.h))
            i1 = int(math.ceil((b[1] * c - p.x0) / p.h))
            j0 = int(math.floor((b[2] * c - p.y0) / p.h))
            j1 = int(math.ceil((b[3] * c - p.y0) / p.h))
            i0, j0 = max(i0, 3), max(j0, 3)
            i1, j1 = min(i1, p.nx - 4), min(j1, p.ny - 4)
            if i1 - i0 < 4 or j1 - j0 < 4:
                raise ValueError(f"caixa do nível {k} pequena demais ou fora do pai")
            h = p.h // 2
            self.levels.append(Level(
                k, 2 * (i1 - i0) + 1, 2 * (j1 - j0) + 1, h,
                p.x0 + i0 * p.h, p.y0 + j0 * p.h, box=(i0, i1, j0, j1),
            ))
        xp = self.xp
        for lev in self.levels:
            lev.sponge = xp.zeros((lev.ny, lev.nx))
            lev.solid = xp.zeros((lev.ny, lev.nx), dtype=bool)
            lev.frozen = np.zeros((lev.ny, lev.nx), dtype=np.bool_)
        for k, lev in enumerate(self.levels):
            if lev.index > 0:
                self._prepare_ring(lev, self.levels[k - 1])
        for lev in self.levels:
            self._update_mask(lev, np.zeros((lev.ny, lev.nx), dtype=np.bool_))
        top = self.levels[0]
        width = max(int(self._sponge_fraction * top.nx), 4)
        ramp = np.clip((np.arange(top.nx) - (top.nx - width)) / width, 0.0, 1.0)
        sponge = np.repeat((self._sponge_strength * ramp ** 2)[None, :], top.ny, axis=0)
        # Faixa fina de viscosidade extra junto à entrada e às paredes: os
        # contornos do domínio são onde o Vreman se anula e o tau encostado em
        # 1/2 deixa crescer os modos de canto. Longe do perfil, sem efeito nele.
        edge = 6
        ramp_e = np.clip(1.0 - np.arange(edge) / edge, 0.0, 1.0) ** 2 * 0.05
        sponge[:, :edge] = np.maximum(sponge[:, :edge], ramp_e[None, :])
        sponge[:edge, :] = np.maximum(sponge[:edge, :], ramp_e[:, None])
        sponge[-edge:, :] = np.maximum(sponge[-edge:, :], ramp_e[::-1][:, None])
        top.sponge = xp.asarray(sponge)
        rho = xp.ones(top.ny)
        self.f_inlet = equilibrium(rho, xp.full(top.ny, self.u_in), xp.zeros(top.ny), xp)

    def _prepare_ring(self, lev: Level, parent: Level) -> None:
        """Índices do anel do filho, da moldura devolvida ao pai e da região
        do pai que fica congelada.

        Anel: os nós da borda do filho, cada um interpolado (bilinear) de até
        quatro nós da borda da caixa no pai. Moldura: as duas camadas do pai
        logo dentro da borda, que recebem os valores do filho; é tudo o que a
        dinâmica do pai fora da caixa enxerga em um passo. O interior além da
        moldura não influencia nada e fica congelado em repouso (sem custo de
        colisão e sem instabilidade onde o pai "atravessaria" o perfil).
        """
        xp = self.xp
        I0, I1, J0, J1 = lev.box
        nx, ny = lev.nx, lev.ny
        jj, ii = np.mgrid[0:ny, 0:nx]
        on_ring = (ii == 0) | (ii == nx - 1) | (jj == 0) | (jj == ny - 1)
        rj, ri = jj[on_ring], ii[on_ring]
        pi, pj = ri / 2.0, rj / 2.0
        i0 = np.floor(pi).astype(np.int64)
        j0 = np.floor(pj).astype(np.int64)
        i1 = np.minimum(i0 + 1, I1 - I0)
        j1 = np.minimum(j0 + 1, J1 - J0)
        wx, wy = pi - i0, pj - j0
        corners = []
        for (cj, ci, w) in ((j0, i0, (1 - wx) * (1 - wy)), (j0, i1, wx * (1 - wy)),
                            (j1, i0, (1 - wx) * wy), (j1, i1, wx * wy)):
            corners.append((xp.asarray(J0 + cj), xp.asarray(I0 + ci), xp.asarray(w)))
        unknown = np.zeros((rj.size, 9), dtype=bool)
        for k in range(1, 9):
            sj, si = rj - CY[k], ri - CX[k]
            unknown[:, k] = (sj < 0) | (sj > ny - 1) | (si < 0) | (si > nx - 1)
        lev.ring = (xp.asarray(rj), xp.asarray(ri), corners, xp.asarray(unknown))
        cj_all = [J0 + j0, J0 + j0, J0 + j1, J0 + j1]
        ci_all = [I0 + i0, I0 + i1, I0 + i0, I0 + i1]
        w_all = [(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy]
        pidx = np.stack([cj * parent.nx + ci for cj, ci in zip(cj_all, ci_all)]).astype(np.int32)
        lev.ring_flat = (xp.asarray(np.ascontiguousarray(pidx)),
                         xp.asarray(np.ascontiguousarray(np.stack(w_all))),
                         xp.asarray((rj * nx + ri).astype(np.int32)))

        PJ, PI = np.mgrid[J0 + 1:J1, I0 + 1:I1]
        frame = ((PJ <= J0 + 2) | (PJ >= J1 - 2) | (PI <= I0 + 2) | (PI >= I1 - 2))
        pj_f, pi_f = PJ[frame], PI[frame]
        lev.restrict = tuple(xp.asarray(a) for a in (
            pj_f, pi_f, 2 * (pj_f - J0), 2 * (pi_f - I0)))
        lev.restrict_flat = (xp.asarray((pj_f * parent.nx + pi_f).astype(np.int32)),
                             xp.asarray((2 * (pj_f - J0) * nx + 2 * (pi_f - I0)).astype(np.int32)))
        parent.frozen[J0 + 3:J1 - 2, I0 + 3:I1 - 2] = True

    def _update_mask(self, lev: Level, solid_np: np.ndarray) -> None:
        mask = lev.frozen | solid_np
        lev.mask_np = np.ascontiguousarray(mask)
        lev.mask = self.xp.asarray(mask)
        lev.mask_idx = self.xp.asarray(np.flatnonzero(mask).astype(np.int32))
        # Faixa de 4 nós junto ao anel com colisão regularizada, mesmo com BGK
        # no resto: o anel é reconstruído só com os momentos hidrodinâmicos, e
        # o salto para o BGK do interior excita modos fantasmas (ruído em
        # xadrez) que o BGK com tau ~ 1/2 não amortece. A regularização os
        # filtra onde eles nascem.
        band = np.zeros_like(mask)
        if lev.index > 0:
            band[:4, :] = band[-4:, :] = True
            band[:, :4] = band[:, -4:] = True
        lev.reg_band_np = np.ascontiguousarray(band)
        lev.reg_band = self.xp.asarray(band)

    def set_reynolds(self, reynolds: float) -> None:
        """Ajusta ``tau`` de todos os níveis (escala convectiva).

        Com ``sgs="auto"`` escolhe o modelo de subgrade: Vreman quando a malha
        resolve a camada limite laminar (Re até :attr:`resolvable_reynolds`),
        Smagorinsky acima disso. Nos testes, o Vreman divergiu sempre que a
        malha ficou muito aquém da camada limite: ele zera a viscosidade
        turbulenta em cisalhamento puro, e um cisalhamento não resolvido com
        ``tau`` encostado em 1/2 explode. O Smagorinsky é dissipativo demais
        para capturar a transição, mas mantém estável a malha grossa.
        """
        self.reynolds = float(reynolds)
        if self.sgs_requested == "auto":
            self.sgs = "vreman" if self.reynolds <= self.resolvable_reynolds else "smagorinsky"
        tau_min = TAU_MIN[self.collision]
        nu_f = self.u_in * self.chord_cells / max(self.reynolds, 1e-9)
        L = self.n_levels - 1
        for lev in self.levels:
            nu = nu_f / 2 ** (L - lev.index)
            lev.tau = max(3.0 * nu + 0.5, tau_min)

    @property
    def tau(self) -> float:
        """``tau`` do nível mais fino."""
        return self.finest.tau

    @property
    def effective_reynolds(self) -> float:
        """Reynolds efetivo (menor que o pedido se algum ``tau`` bateu no mínimo)."""
        L = self.n_levels - 1
        worst = float("inf")
        for lev in self.levels:
            nu = (lev.tau - 0.5) / 3.0 * 2 ** (L - lev.index)
            worst = min(worst, self.u_in * self.chord_cells / nu if nu > 0 else float("inf"))
        return worst

    @property
    def resolvable_reynolds(self) -> float:
        """Reynolds até o qual a camada limite laminar é resolvida (~8 células)."""
        return resolvable_reynolds(self.chord_cells)

    def set_alpha(self, alpha_deg: float) -> None:
        """Reposiciona o perfil (rotação em torno de c/4) no nível mais fino."""
        from matplotlib.path import Path as MplPath

        self.alpha = float(alpha_deg)
        lev = self.finest
        th = np.radians(-self.alpha)
        c, s = np.cos(th), np.sin(th)
        x = self._x0 - 0.25
        y = self._y0
        xc = (x * c - y * s + 0.25) * self.chord_cells
        yc = (x * s + y * c) * self.chord_cells
        # Coordenadas na grade do nível fino (h = 1).
        xr = xc - lev.x0
        yr = yc - lev.y0
        margin = 3
        if (xr.min() < margin or yr.min() < margin or xr.max() > lev.nx - 1 - margin
                or yr.max() > lev.ny - 1 - margin):
            raise ValueError(
                f"o perfil a α = {alpha_deg:.1f}° sai da caixa do nível fino; "
                "aumente a caixa ou reduza o ângulo"
            )
        gy, gx = np.mgrid[: lev.ny, : lev.nx]
        solid = MplPath(np.column_stack([xr, yr])).contains_points(
            np.column_stack([gx.ravel() + 0.0, gy.ravel() + 0.0])
        ).reshape(lev.ny, lev.nx)
        self.outline = (xr, yr)
        self.outline_chord = (xc / self.chord_cells, yc / self.chord_cells)
        links = build_links(solid, self.outline, self.interpolated)
        self.links = links
        xp = self.xp
        self._solid_np = solid
        lev.solid = xp.asarray(solid)
        self._update_mask(lev, solid)
        self._dlinks = tuple(xp.asarray(a) for a in (
            links.y, links.x, links.i, OPP[links.i], links.q, links.yb, links.xb,
            links.back_fluid, CX[links.i].astype(float), CY[links.i].astype(float),
        ))
        self._flinks = tuple(xp.asarray(np.ascontiguousarray(a)) for a in (
            (links.y * lev.nx + links.x).astype(np.int32),
            (links.yb * lev.nx + links.xb).astype(np.int32),
            links.i.astype(np.int32), OPP[links.i].astype(np.int32),
            links.q.astype(float), links.back_fluid.astype(bool),
        ))
        if lev.f is not None:
            lev.f[lev.mask] = xp.asarray(W)
        self.history.clear()

    @property
    def solid(self) -> np.ndarray:
        return self._solid_np

    def reset(self) -> None:
        """Reinicia o escoamento em equilíbrio com a entrada."""
        xp = self.xp
        # Com rampa, parte do repouso: a partida impulsiva gera um pulso
        # acústico e cisalhamentos que divergem com tau encostado em 1/2.
        u0 = 0.0 if self.ramp_flow_times > 0 else self.u_in
        for lev in self.levels:
            if self.potential_start and u0 > 0:
                rho_np, ux_np, uy_np = self._potential_field(lev)
                lev.f = equilibrium(xp.asarray(rho_np), xp.asarray(ux_np), xp.asarray(uy_np), xp)
                continue
            rho = xp.ones((lev.ny, lev.nx))
            ux = xp.full((lev.ny, lev.nx), u0)
            lev.f = equilibrium(rho, ux, xp.zeros_like(rho), xp)
        for lev in self.levels:
            lev.f[lev.mask] = xp.asarray(W)
        self._coarse_clock = 0
        self.steps_done = 0
        self._fx = self._fy = 0.0
        self.history.clear()

    def _potential_field(self, lev: Level, max_points: int = 40000):
        """Escoamento potencial (método de painéis) como condição inicial.

        Partir de ``u`` uniforme com o perfil já no lugar é uma partida
        impulsiva: um pulso acústico e camadas de cisalhamento instantâneas
        que divergem com ``tau`` encostado em 1/2. O escoamento potencial com
        circulação já tem o campo de velocidade e de pressão quase certos
        fora da camada limite. Avaliado numa grade reduzida e interpolado.
        """
        from scipy.interpolate import RegularGridInterpolator

        from flow.panel import HessSmith, resample_for_panels

        if getattr(self, "_panel_alpha", None) != self.alpha:
            xp_, yp_ = resample_for_panels(self._x0, self._y0, 160)
            self._panel = HessSmith(xp_, yp_)
            self._panel_sol = self._panel.solve(self.alpha)
            self._panel_alpha = self.alpha
        step = max(int(math.ceil(math.sqrt(lev.nx * lev.ny / max_points))), 1)
        ii = np.unique(np.r_[np.arange(0, lev.nx, step), lev.nx - 1])
        jj = np.unique(np.r_[np.arange(0, lev.ny, step), lev.ny - 1])
        c = self.chord_cells
        # Escoamento livre na horizontal e perfil girado de alpha: no
        # referencial do perfil, o vento vem com ângulo alpha.
        th = np.radians(self.alpha)
        X = (lev.x0 + ii * lev.h) / c
        Y = (lev.y0 + jj * lev.h) / c
        gx, gy = np.meshgrid(X, Y)
        # Para o referencial do perfil (rotação +alpha em torno de c/4).
        xr = (gx - 0.25) * np.cos(th) - gy * np.sin(th) + 0.25
        yr = (gx - 0.25) * np.sin(th) + gy * np.cos(th)
        u, v = self._panel.velocity_field(xr, yr, self._panel_sol)
        # De volta ao referencial do túnel.
        ut = u * np.cos(th) + v * np.sin(th)
        vt = -u * np.sin(th) + v * np.cos(th)
        inside = ~np.isfinite(ut)
        ut[inside] = 0.0
        vt[inside] = 0.0
        # Junto aos painéis a solução potencial é singular; |V| > 2·U não
        # existe no escoamento real e, em unidades de rede, seria supersônico.
        mag = np.hypot(ut, vt)
        scale = np.where(mag > 2.0, 2.0 / np.maximum(mag, 1e-12), 1.0)
        ut *= scale
        vt *= scale
        speed2 = ut ** 2 + vt ** 2
        speed2[inside] = 1.0
        fy, fx = np.meshgrid(np.arange(lev.ny), np.arange(lev.nx), indexing="ij")
        pts = np.column_stack([fy.ravel(), fx.ravel()])
        out = []
        for data in (ut, vt, speed2):
            interp = RegularGridInterpolator((jj, ii), data)
            out.append(interp(pts).reshape(lev.ny, lev.nx))
        ux, uy, s2 = out
        rho = 1.0 + 3.0 * 0.5 * self.u_in ** 2 * (1.0 - s2)
        return rho, ux * self.u_in, uy * self.u_in

    # ------------------------------------------------------------------ #
    # Passo de tempo
    # ------------------------------------------------------------------ #
    def _level_sgs(self, lev: Level) -> str:
        """Modelo de subgrade do nível.

        Com Vreman, só o nível do perfil usa Vreman; os grossos usam
        Smagorinsky. Longe do perfil o escoamento é irrotacional, o Vreman dá
        viscosidade turbulenta nula, e com ``tau`` a 10⁻⁴ de 1/2 os modos em
        tabuleiro de xadrez (ruído ponto a ponto gerado nas interfaces entre
        níveis) não são amortecidos. O Smagorinsky os amortece e não muda
        nada onde o escoamento é suave.
        """
        if self.sgs == "vreman" and lev is not self.finest:
            return "smagorinsky"
        return self.sgs

    def _collide_stream(self, lev: Level):
        xp = self.xp
        if self.backend == "numba":
            rho = np.empty((lev.ny, lev.nx))
            ux = np.empty_like(rho)
            uy = np.empty_like(rho)
            _macro_nb(lev.f, rho, ux, uy)
            post = np.empty_like(lev.f)
            _collide_nb(lev.f, post, rho, ux, uy, lev.tau, _COLLISION_CODE[self.collision],
                        _SGS_CODE[self._level_sgs(lev)], lev.sponge, lev.mask_np,
                        lev.reg_band_np)
            g = np.empty_like(post)
            _stream_nb(post, g)
        elif self.backend == "cupy" and self._cuda_ok:
            post, g = _collide_stream_cuda(_CUDA_KERNELS, lev.f, lev.tau, self.collision,
                                           self._level_sgs(lev), lev.sponge, lev.mask, lev.reg_band)
        else:
            post = _collide_xp(xp, lev.f, lev.tau, self.collision, self._level_sgs(lev),
                               lev.sponge, lev.mask, lev.reg_band)
            g = _stream_xp(xp, post)
        return post, g

    def _bouzidi(self, post, g) -> None:
        ly, lx, li, lo, q, yb, xb, back, cxi, cyi = self._dlinks
        if ly.size == 0:
            return
        xp = self.xp
        fi = post[ly, lx, li]
        small = (q < 0.5) & back
        ql = xp.where(q < 0.5, 0.5, q)
        interp_small = 2 * q * fi + (1 - 2 * q) * post[yb, xb, li]
        interp_large = fi / (2 * ql) + (2 * ql - 1) / (2 * ql) * post[ly, lx, lo]
        new = xp.where(small, interp_small, interp_large)
        g[ly, lx, lo] = new
        momentum = fi + new
        self._fx_acc = self._fx_acc + xp.sum(cxi * momentum)
        self._fy_acc = self._fy_acc + xp.sum(cyi * momentum)
        self._n_fine += 1

    def _inlet(self):
        """Populações de entrada, com rampa suave (cosseno) na partida."""
        if self.ramp_flow_times <= 0:
            return self.f_inlet
        t = self._coarse_clock * self.fine_steps_per_step * self.u_in / self.chord_cells
        if t >= self.ramp_flow_times:
            return self.f_inlet
        factor = 0.5 * (1.0 - math.cos(math.pi * t / self.ramp_flow_times))
        xp = self.xp
        ny = self.levels[0].ny
        return equilibrium(xp.ones(ny), xp.full(ny, self.u_in * factor), xp.zeros(ny), xp)

    def _domain_bc(self, g) -> None:
        xp = self.xp
        mirror = xp.asarray(MIRROR_Y)
        g[0, :, :] = g[1, :, :][:, mirror]
        g[-1, :, :] = g[-2, :, :][:, mirror]
        g[:, 0, :] = self._inlet()
        col = g[:, -2, :]
        rho, ux, uy, *_ = moments(col, xp)
        g[:, -1, :] = equilibrium(xp.ones_like(rho), ux, uy, xp)

    def _ring_moments(self, parent: Level, child: Level):
        """Momentos do pai interpolados nos nós do anel do filho."""
        xp = self.xp
        _, _, corners, _ = child.ring
        total = None
        for pj, pi, w in corners:
            m = moments(parent.f[pj, pi, :], xp)
            part = tuple(w * a for a in m)
            total = part if total is None else tuple(t + q for t, q in zip(total, part))
        return total

    def _apply_ring(self, child: Level, parent: Level, mom) -> None:
        rj, ri, _, unknown = child.ring
        rho, ux, uy, pxx, pxy, pyy = mom
        s = 0.5 * child.tau / parent.tau
        child.f[rj, ri, :] = reconstruct(rho, ux, uy, s * pxx, s * pxy, s * pyy, self.xp)

    def _restrict(self, child: Level, parent: Level) -> None:
        pj, pi, cj, ci = child.restrict
        rho, ux, uy, pxx, pxy, pyy = moments(child.f[cj, ci, :], self.xp)
        s = 2.0 * parent.tau / child.tau
        parent.f[pj, pi, :] = reconstruct(rho, ux, uy, s * pxx, s * pxy, s * pyy, self.xp)

    def _use_fused(self, mode) -> None:
        """``True``/``"cuda"``: núcleos CUDA; ``"flat"``: mesma organização em ``xp``
        (testes); ``False``: caminho genérico."""
        if mode in (True, "cuda"):
            self._ops = _CudaOps(_CUDA_KERNELS)
        elif mode == "flat":
            self._ops = _FlatOps(self.xp)
        else:
            self._ops = None

    def _advance_fused(self, k: int, ring_m=None) -> None:
        ops = self._ops
        xp = self.xp
        lev = self.levels[k]
        child = self.levels[k + 1] if k + 1 < self.n_levels else None
        if child is not None:
            m0 = ops.ring_mom(lev, child)
        post, g = self._collide_stream(lev)
        post = xp.ascontiguousarray(post)
        g = xp.ascontiguousarray(g)
        if child is None:
            ops.bouzidi(self, post, g)
            self._n_fine += 1
        ops.mask(lev, g)
        lev.f = g
        if k == 0:
            self._domain_bc(g)
        else:
            ops.ring_apply(lev, self.levels[k - 1], ring_m)
        if child is not None:
            m1 = ops.ring_mom(lev, child)
            half = 0.5 * (m0 + m1)
            self._advance_fused(k + 1, half)
            self._advance_fused(k + 1, m1)
            ops.restrict(child, lev)

    def _advance(self, k: int, ring_moments=None) -> None:
        if self._ops is not None:
            return self._advance_fused(k, ring_moments)
        lev = self.levels[k]
        child = self.levels[k + 1] if k + 1 < self.n_levels else None
        if child is not None:
            m0 = self._ring_moments(lev, child)
        post, g = self._collide_stream(lev)
        if child is None:
            self._bouzidi(post, g)
        g[lev.mask] = self.xp.asarray(W)
        lev.f = g
        if k == 0:
            self._domain_bc(g)
        else:
            self._apply_ring(lev, self.levels[k - 1], ring_moments)
        if child is not None:
            m1 = self._ring_moments(lev, child)
            half = tuple(0.5 * (a + b) for a, b in zip(m0, m1))
            self._advance(k + 1, half)
            self._advance(k + 1, m1)
            self._restrict(child, lev)

    def step(self, steps: int = 20) -> None:
        """Avança ``steps`` passos do nível grosso e registra os coeficientes."""
        steps = max(int(steps), 1)
        self._fx_acc = 0.0
        self._fy_acc = 0.0
        self._n_fine = 0
        if self._ops is not None:
            self._facc = self.xp.zeros(2)
            for lev in self.levels:
                if not lev.f.flags.c_contiguous:
                    lev.f = self.xp.ascontiguousarray(lev.f)
        for _ in range(steps):
            self._advance(0)
            self._coarse_clock += 1
        if self._ops is not None:
            self._fx_acc, self._fy_acc = self._facc[0], self._facc[1]
        check = to_numpy(self.finest.f[self.finest.ny // 2, :, 0])
        if not np.all(np.isfinite(check)):
            self.reset()
            raise FloatingPointError(
                "a simulação divergiu; reduza o Reynolds, aumente a malha ou use a "
                "colisão regularizada"
            )
        n = max(self._n_fine, 1)
        self._fx = float(to_numpy(self._fx_acc)) / n
        self._fy = float(to_numpy(self._fy_acc)) / n
        self.steps_done += steps
        cl, cd = self.coefficients()
        self.history.append((self.flow_through_times, cl, cd))
        if len(self.history) > 20000:
            del self.history[:5000]

    @property
    def fine_steps_per_step(self) -> int:
        return 2 ** (self.n_levels - 1)

    @property
    def flow_through_times(self) -> float:
        """Quantas vezes o escoamento atravessou uma corda."""
        return self.steps_done * self.fine_steps_per_step * self.u_in / self.chord_cells

    @property
    def cells(self) -> int:
        return sum(lev.nx * lev.ny for lev in self.levels)

    @property
    def work_per_step(self) -> int:
        """Atualizações de célula por passo do nível grosso."""
        return sum(lev.nx * lev.ny * 2 ** lev.index for lev in self.levels)

    def coefficients(self) -> Tuple[float, float]:
        """``(CL, CD)`` por troca de momento (qualitativos)."""
        q = 0.5 * self.u_in ** 2 * self.chord_cells
        if q <= 0:
            return 0.0, 0.0
        return self._fy / q, self._fx / q

    def averaged(self, n_periods: int = 3, tolerance: float = 0.03) -> Dict[str, float]:
        """Média periódica do histórico desde o último reinício ou troca de α."""
        if not self.history:
            return periodic_average([], [], [])
        h = np.asarray(self.history)
        return periodic_average(h[:, 0] - h[0, 0], h[:, 1], h[:, 2], n_periods, tolerance)

    def run_until_converged(
        self, max_flow_times: float = 25.0, tolerance: float = 0.03,
        n_periods: int = 3, chunk: Optional[int] = None,
        progress=None, cancelled=None,
    ) -> Dict[str, float]:
        """Avança até a média periódica convergir ou o tempo acabar."""
        per_ft = self.chord_cells / self.u_in / self.fine_steps_per_step
        chunk = chunk or max(int(per_ft / 50), 1)
        check_every = max(int(0.5 * per_ft / chunk), 1)
        t_start = self.flow_through_times
        n = 0
        while self.flow_through_times - t_start < max_flow_times:
            if cancelled is not None and cancelled():
                break
            self.step(chunk)
            n += 1
            if progress is not None:
                progress(self.flow_through_times - t_start, max_flow_times)
            if n % check_every == 0 and self.averaged(n_periods, tolerance)["converged"]:
                break
        stats = self.averaged(n_periods, tolerance)
        stats["flow_times"] = self.flow_through_times - t_start
        return stats

    # ------------------------------------------------------------------ #
    # Visualização
    # ------------------------------------------------------------------ #
    def _level_fields(self, lev: Level, fields: Sequence[str] = ("speed", "vorticity", "pressure"),
                      ) -> Dict[str, np.ndarray]:
        # Momentos calculados no próprio dispositivo: na GPU, só os campos
        # pedidos atravessam o barramento.
        rho, ux, uy, *_ = moments(lev.f, self.xp)
        need_u = "speed" in fields or "vorticity" in fields
        ux = to_numpy(ux) if need_u else None
        uy = to_numpy(uy) if need_u else None
        solid = self._solid_np if lev is self.finest else np.zeros((lev.ny, lev.nx), dtype=bool)
        out: Dict[str, np.ndarray] = {}
        if need_u:
            ux = np.where(solid, 0.0, ux)
            uy = np.where(solid, 0.0, uy)
        if "speed" in fields:
            out["speed"] = np.hypot(ux, uy) / self.u_in
        if "vorticity" in fields:
            out["vorticity"] = ((np.gradient(uy, axis=1) - np.gradient(ux, axis=0))
                                * self.chord_cells / (self.u_in * lev.h))
        if "pressure" in fields:
            top = to_numpy(self.levels[0].f[:, 1, :])
            rho_ref = float(np.median(top.sum(axis=-1)))
            out["pressure"] = (to_numpy(rho) - rho_ref) / 3.0 / (0.5 * self.u_in ** 2)
        for a in out.values():
            a[solid] = np.nan
        return out

    def render(self, field: str, extent: Sequence[float], width: int = 640) -> np.ndarray:
        """Campo amostrado numa imagem uniforme em cordas, usando o nível mais
        fino disponível em cada pixel.

        Args:
            field: ``speed``, ``vorticity`` ou ``pressure``.
            extent: ``(xmin, xmax, ymin, ymax)`` em cordas.
            width: Pixels na horizontal.
        """
        x0, x1, y0, y1 = extent
        height = max(int(width * (y1 - y0) / (x1 - x0)), 2)
        X, Y = np.meshgrid(np.linspace(x0, x1, width), np.linspace(y0, y1, height))
        img = np.full(X.shape, np.nan)
        filled = np.zeros(X.shape, dtype=bool)
        c = self.chord_cells
        for lev in reversed(self.levels):
            data = self._level_fields(lev, (field,))[field]
            i = np.rint((X * c - lev.x0) / lev.h).astype(int)
            j = np.rint((Y * c - lev.y0) / lev.h).astype(int)
            inside = (i >= 1) & (i <= lev.nx - 2) & (j >= 1) & (j <= lev.ny - 2) & ~filled
            img[inside] = data[j[inside], i[inside]]
            filled |= inside
        return img

    def level_extents(self) -> List[Tuple[float, float, float, float]]:
        """Contorno de cada nível em cordas (para desenhar as caixas)."""
        c = self.chord_cells
        return [(lev.x0 / c, (lev.x0 + (lev.nx - 1) * lev.h) / c,
                 lev.y0 / c, (lev.y0 + (lev.ny - 1) * lev.h) / c) for lev in self.levels]

    def snapshot(self) -> "LBMSnapshot":
        """Campos do nível mais fino, na grade dele."""
        d = self._level_fields(self.finest)
        return LBMSnapshot(speed=d["speed"], vorticity=d["vorticity"],
                           pressure=d["pressure"], solid=self._solid_np)

    def describe(self) -> str:
        """Resumo da malha e do custo."""
        parts = [f"{lev.nx}×{lev.ny}" for lev in self.levels]
        return (f"{self.n_levels} nível(is): {' → '.join(parts)}; corda fina = "
                f"{self.chord_cells:.0f} células; {self.cells / 1e6:.2f} M células; "
                f"motor {self.backend}"
                + (" (CUDA fundido)" if isinstance(self._ops, _CudaOps)
                   else " (CUDA)" if self._cuda_ok else ""))


@dataclass
class LBMSnapshot:
    """Campos instantâneos para visualização."""

    speed: np.ndarray
    vorticity: np.ndarray
    pressure: np.ndarray
    solid: np.ndarray


class LBMWindTunnel(LBMSolver):
    """Túnel de vento de malha uniforme (a interface do túnel interativo).

    Mantém a assinatura original: domínio ``nx × ny`` com a corda ocupando
    ``chord_fraction·nx`` e o perfil a 30% do comprimento.

    Args:
        x, y: Contorno do perfil.
        alpha_deg: Ângulo de ataque [graus].
        reynolds: Reynolds.
        nx, ny: Dimensões da malha.
        chord_fraction: Fração de ``nx`` ocupada pela corda.
        u_lattice: Velocidade de entrada.
        use_numba: Compatibilidade: ``False`` força NumPy.
        interpolated: Contorno de Bouzidi.
        collision, sgs: Ver :class:`LBMSolver` (padrões da versão original).
        backend: ``auto``, ``numba``, ``numpy`` ou ``cupy``; tem precedência
            sobre ``use_numba``.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        alpha_deg: float = 0.0,
        reynolds: float = 2000.0,
        nx: int = 320,
        ny: int = 160,
        chord_fraction: float = 0.35,
        u_lattice: float = 0.08,
        use_numba: bool = True,
        interpolated: bool = True,
        collision: str = "bgk",
        sgs: str = "smagorinsky",
        backend: Optional[str] = None,
        ramp_flow_times: float = 0.0,
    ) -> None:
        if nx < 40 or ny < 20:
            raise ValueError("malha muito pequena (mínimo 40 x 20)")
        if backend is None:
            backend = "numba" if (use_numba and HAS_NUMBA) else "numpy"
        chord = chord_fraction * nx
        # Mesmo posicionamento da versão original: c/4 em 0,30·nx + c/4.
        x_le = 0.30 * nx
        box = (-x_le / chord, (nx - 1 - x_le) / chord, -0.5 * ny / chord, (ny - 1 - 0.5 * ny) / chord)
        super().__init__(
            x, y, alpha_deg=alpha_deg, reynolds=reynolds, chord_cells=chord, n_levels=1,
            boxes=[box], u_lattice=u_lattice, collision=collision, sgs=sgs,
            backend=backend, interpolated=interpolated, ramp_flow_times=ramp_flow_times,
        )

    @property
    def nx(self) -> int:
        return self.levels[0].nx

    @property
    def ny(self) -> int:
        return self.levels[0].ny

    @property
    def use_numba(self) -> bool:
        return self.backend == "numba"

    @property
    def f(self):
        return to_numpy(self.levels[0].f)

    @property
    def sponge(self):
        return to_numpy(self.levels[0].sponge)
