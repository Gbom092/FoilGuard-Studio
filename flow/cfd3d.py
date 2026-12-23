"""CFD 3D da aeronave completa no OpenFOAM (snappyHexMesh + simpleFoam).

Malha:

* um STL por superfície (asa, profundor, deriva, fuselagem) em
  ``constant/triSurface``: cada uma vira um *patch* próprio, com forças,
  y⁺ e Cp separados;
* ``blockMesh`` gera a caixa (meio modelo com plano de simetria em ``y = 0``;
  modelo inteiro quando há derrapagem), ``snappyHexMesh`` refina na
  superfície e nas arestas, numa caixa em volta da aeronave e numa caixa de
  esteira atrás da asa até depois da empenagem, e cresce camadas prismáticas
  com a **primeira camada pelo y⁺ alvo** (estimativa de placa plana);
* ``checkMesh`` dá a qualidade (células, não ortogonalidade, assimetria).

Solver (as lições do CFD 2D, valem igual aqui):

* **arranque suave** nas primeiras iterações (upwind de 1ª ordem e relaxação
  baixa) e troca para o esquema final sem parar o caso;
* **continuação**: começa no ângulo mais perto de +2°, e cada ângulo seguinte
  parte do campo do vizinho já resolvido (só muda a direção na entrada), sem
  arranque suave;
* se o CL ainda oscila no fim, **retoma** o mesmo caso com relaxação menor;
* ``forceCoeffs`` total e por superfície, ``yPlus`` e a pressão em todas as
  superfícies (para o Cp nas seções da asa, comparável ao método de painéis).

GCI opcional: o mesmo ângulo em três malhas de fundo (razão de refino 1,5).

A execução passa pelo mesmo lançador do CFD 2D (WSL no Windows, bash no Linux);
``runner`` pode ser trocado (testes).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aircraft.geometry import Aircraft

FIELDS = ("U", "p", "k", "omega", "nut")


@dataclass
class Case3DSettings:
    speed_ms: float = 15.0
    nu: float = 1.5e-5
    alphas: List[float] = field(default_factory=lambda: [0.0, 4.0, 8.0])
    beta: float = 0.0                       # derrapagem [°] (≠ 0: modelo inteiro)
    #: Tamanho da célula de fundo em frações da corda média.
    background_cells_per_chord: float = 2.0
    #: Níveis de refino na superfície (mín, máx) e de feições.
    surface_level: tuple = (3, 4)
    feature_level: int = 4
    #: Caixa de refino ao redor da aeronave e caixa de esteira (níveis).
    box_level: int = 2
    wake_level: int = 3
    layers: int = 3
    layer_expansion: float = 1.25
    final_layer: float = 0.4                # usado só sem y⁺ alvo (espessura relativa)
    #: y⁺ alvo da primeira camada (0 = camadas por espessura relativa).
    target_yplus: float = 30.0
    iterations: int = 1500
    ramp_iterations: int = 300
    continuation: bool = True
    start_alpha: float = 2.0
    oscillation_retry: bool = True
    turbulence_intensity: float = 0.005
    viscosity_ratio: float = 5.0
    procs: int = 1
    sample_cp: bool = True
    #: Distâncias da caixa em comprimentos da aeronave (montante, jusante,
    #: lateral e vertical).
    upstream: float = 2.0
    downstream: float = 4.0
    lateral: float = 1.5
    vertical: float = 2.0

    @property
    def half_model(self) -> bool:
        return abs(self.beta) < 1e-9

    def validate(self) -> None:
        if self.speed_ms <= 0 or self.nu <= 0:
            raise ValueError("CFD 3D: velocidade e viscosidade devem ser positivas.")
        if not self.alphas:
            raise ValueError("CFD 3D: informe ao menos um ângulo.")
        if self.iterations < 50:
            raise ValueError("CFD 3D: poucas iterações (mínimo 50).")
        if self.surface_level[1] < self.surface_level[0]:
            raise ValueError("CFD 3D: nível de refino máximo menor que o mínimo.")
        if self.ramp_iterations >= self.iterations:
            raise ValueError("CFD 3D: o arranque suave precisa ser menor que o total de iterações.")


def _header(cls: str, obj: str, location: str = "system") -> str:
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n    location    \"{location}\";\n    object      {obj};\n}}\n\n")


def patch_name(name: str) -> str:
    """Nome de patch válido no OpenFOAM (ASCII, sem espaços)."""
    import unicodedata

    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_").lower() or "superficie"
    return s if s[0].isalpha() else "s_" + s


def parts(aircraft: Aircraft, folder=None) -> Dict[str, np.ndarray]:
    """Triângulos de cada parte (nome do patch → ``(n, 3, 3)``)."""
    from aircraft.export3d import airfoil_resolver, fuselage_triangles, surface_triangles

    resolve = airfoil_resolver(folder)
    out: Dict[str, np.ndarray] = {}
    for s in aircraft.surfaces:
        name = patch_name(s.name)
        while name in out:
            name += "_2"
        out[name] = surface_triangles(s, resolve)
    if aircraft.fuselage is not None:
        tris = fuselage_triangles(aircraft)
        if tris.size:
            out["fuselagem"] = tris
    return out


def _write_ascii_stl(path: Path, name: str, tris: np.ndarray) -> None:
    v1, v2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    nrm = np.cross(v1, v2)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    lines = [f"solid {name}"]
    for n, t in zip(nrm, tris):
        lines.append(f" facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n  outer loop")
        lines += [f"   vertex {p[0]:.7e} {p[1]:.7e} {p[2]:.7e}" for p in t]
        lines.append("  endloop\n endfacet")
    lines.append(f"endsolid {name}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def first_layer_height(speed: float, nu: float, chord: float, yplus: float) -> float:
    """Altura da primeira célula para o y⁺ pedido (placa plana turbulenta,
    :math:`C_f = 0{,}026\\,Re^{-1/7}`)."""
    re_c = max(speed * chord / nu, 1e3)
    cf = 0.026 * re_c ** (-1.0 / 7.0)
    u_tau = speed * math.sqrt(cf / 2.0)
    return yplus * nu / max(u_tau, 1e-9)


def write_mesh_case(case: Path, aircraft: Aircraft, s: Case3DSettings, folder=None,
                    cells_per_chord: Optional[float] = None) -> Dict[str, object]:
    """Caso da malha: STLs, blockMesh, snappyHexMesh e o script ``Allmesh``."""
    s.validate()
    case = Path(case)
    for sub in ("system", "constant/triSurface", "0"):
        (case / sub).mkdir(parents=True, exist_ok=True)
    geo = parts(aircraft, folder)
    for name, tris in geo.items():
        _write_ascii_stl(case / "constant/triSurface" / f"{name}.stl", name, tris)
    pts = np.concatenate([t.reshape(-1, 3) for t in geo.values()])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    length = float(max(hi[0] - lo[0], hi[1] - lo[1], 1e-3))
    mac = aircraft.reference_chord
    half = s.half_model
    x0, x1 = lo[0] - s.upstream * length, hi[0] + s.downstream * length
    y1 = hi[1] + s.lateral * length
    y0 = 0.0 if half else -y1
    z0, z1 = lo[2] - s.vertical * length, hi[2] + s.vertical * length
    cpc = cells_per_chord if cells_per_chord is not None else s.background_cells_per_chord
    h = mac / max(cpc, 0.1)
    n = [max(4, int(math.ceil((b - a) / h))) for a, b in ((x0, x1), (y0, y1), (z0, z1))]
    verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    vtxt = "\n".join(f"    ({x:.6g} {y:.6g} {z:.6g})" for x, y, z in verts)
    side = ("    symmetry { type symmetryPlane; faces ((0 1 5 4)); }\n"
            "    farfield { type patch; faces ((3 7 6 2) (0 3 2 1) (4 5 6 7)); }\n") if half else (
        "    farfield { type patch; faces ((3 7 6 2) (0 3 2 1) (4 5 6 7) (0 1 5 4)); }\n")
    (case / "system/blockMeshDict").write_text(
        _header("dictionary", "blockMeshDict") + "convertToMeters 1;\n\nvertices\n(\n" + vtxt + "\n);\n\n"
        f"blocks\n(\n    hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1)\n);\n\n"
        "boundary\n(\n"
        "    inlet { type patch; faces ((0 4 7 3)); }\n"
        "    outlet { type patch; faces ((1 2 6 5)); }\n" + side + ");\n")
    smin, smax = s.surface_level
    pad = 0.3 * length
    ylo = 0.0 if half else lo[1] - pad
    box = f"min ({lo[0] - pad:.6g} {ylo:.6g} {lo[2] - pad:.6g}); max ({hi[0] + 0.6 * length:.6g} {hi[1] + pad:.6g} " \
          f"{hi[2] + pad:.6g});"
    wing = aircraft.wing
    w_te = wing.position[0] + max(sec.offset + sec.chord for sec in wing.sections)
    w_span = wing.sections[-1].y
    wake = (f"min ({w_te - 0.1 * mac:.6g} {0.0 if half else -1.05 * w_span:.6g} {wing.position[2] - 0.5 * mac:.6g}); "
            f"max ({hi[0] + 0.5 * length:.6g} {1.05 * w_span:.6g} {wing.position[2] + 0.6 * mac:.6g});")
    # Ponto dentro do fluido: longe a montante, fora de qualquer superfície.
    loc = f"({x0 + 0.37 * (lo[0] - x0):.6g} {0.5 * (max(y0, 0.0) + y1) + 0.013 * length:.6g} " \
          f"{z1 - 0.29 * (z1 - hi[2]):.6g})"
    feats = "\n".join(f"{nm}.stl\n{{\n    extractionMethod extractFromSurface;\n"
                      "    extractFromSurfaceCoeffs { includedAngle 150; }\n    writeObj no;\n}\n" for nm in geo)
    (case / "system/surfaceFeatureExtractDict").write_text(_header("dictionary", "surfaceFeatureExtractDict") + feats)
    (case / "system/surfaceFeaturesDict").write_text(
        _header("dictionary", "surfaceFeaturesDict") + "surfaces (" + " ".join(f"\"{nm}.stl\"" for nm in geo)
        + ");\nincludedAngle 150;\n")
    if s.target_yplus > 0:
        y1st = first_layer_height(s.speed_ms, s.nu, mac, s.target_yplus)
        layer_spec = (f"    relativeSizes false;\n    firstLayerThickness {y1st:.4g};\n"
                      f"    expansionRatio {s.layer_expansion:g};\n    minThickness {0.3 * y1st:.4g};\n")
    else:
        y1st = float("nan")
        layer_spec = (f"    relativeSizes true;\n    expansionRatio {s.layer_expansion:g};\n"
                      f"    finalLayerThickness {s.final_layer:g};\n    minThickness 0.1;\n")
    geom = "".join(f"    {nm}.stl {{ type triSurfaceMesh; name {nm}; }}\n" for nm in geo)
    refs = "".join(f"        {nm} {{ level ({smin} {smax}); patchInfo {{ type wall; }} }}\n" for nm in geo)
    lays = "".join(f"        {nm} {{ nSurfaceLayers {int(s.layers)}; }}\n" for nm in geo)
    featl = " ".join(f"{{ file \"{nm}.eMesh\"; level {s.feature_level}; }}" for nm in geo)
    (case / "system/snappyHexMeshDict").write_text(
        _header("dictionary", "snappyHexMeshDict") +
        "castellatedMesh true;\nsnap true;\naddLayers " + ("true" if s.layers > 0 else "false") + ";\n\n"
        "geometry\n{\n" + geom +
        f"    refinementBox {{ type searchableBox; {box} }}\n    wakeBox {{ type searchableBox; {wake} }}\n}}\n\n"
        "castellatedMeshControls\n{\n    maxLocalCells 4000000;\n    maxGlobalCells 20000000;\n"
        "    minRefinementCells 10;\n    maxLoadUnbalance 0.10;\n    nCellsBetweenLevels 3;\n"
        f"    features ( {featl} );\n"
        "    refinementSurfaces\n    {\n" + refs + "    }\n"
        "    resolveFeatureAngle 30;\n"
        f"    refinementRegions\n    {{\n        refinementBox {{ mode inside; levels ((1E15 {s.box_level})); }}\n"
        f"        wakeBox {{ mode inside; levels ((1E15 {s.wake_level})); }}\n    }}\n"
        f"    locationInMesh {loc};\n    allowFreeStandingZoneFaces true;\n}}\n\n"
        "snapControls\n{\n    nSmoothPatch 3;\n    tolerance 2.0;\n    nSolveIter 50;\n    nRelaxIter 5;\n"
        "    nFeatureSnapIter 10;\n    implicitFeatureSnap false;\n    explicitFeatureSnap true;\n"
        "    multiRegionFeatureSnap false;\n}\n\n"
        "addLayersControls\n{\n" + layer_spec +
        "    layers\n    {\n" + lays + "    }\n"
        "    nGrow 0;\n    featureAngle 60;\n    slipFeatureAngle 30;\n"
        "    nRelaxIter 3;\n    nSmoothSurfaceNormals 1;\n    nSmoothNormals 3;\n    nSmoothThickness 10;\n"
        "    maxFaceThicknessRatio 0.5;\n    maxThicknessToMedialRatio 0.3;\n    minMedianAxisAngle 90;\n"
        "    nBufferCellsNoExtrude 0;\n    nLayerIter 50;\n}\n\n"
        "meshQualityControls\n{\n    maxNonOrtho 65;\n    maxBoundarySkewness 20;\n    maxInternalSkewness 4;\n"
        "    maxConcave 80;\n    minVol 1e-13;\n    minTetQuality 1e-15;\n    minArea -1;\n    minTwist 0.02;\n"
        "    minDeterminant 0.001;\n    minFaceWeight 0.05;\n    minVolRatio 0.01;\n    minTriangleTwist -1;\n"
        "    nSmoothScale 4;\n    errorReduction 0.75;\n}\n\nmergeTolerance 1e-6;\n")
    _control(case, "simpleFoam", 1, functions="functions {}\n")
    _schemes(case, final=True)
    (case / "Allmesh").write_text(
        "#!/bin/bash\nset -o pipefail\n"
        "(surfaceFeatureExtract > log.surfaceFeatures 2>&1 || surfaceFeatures > log.surfaceFeatures 2>&1)\n"
        "blockMesh > log.blockMesh 2>&1 || exit 21\n"
        "snappyHexMesh -overwrite > log.snappyHexMesh 2>&1 || exit 22\n"
        "checkMesh > log.checkMesh 2>&1 || true\n"
        "echo ok > mesh.done\n", encoding="utf-8")
    info = {"background": n, "box": [x0, x1, y0, y1, z0, z1], "length": length, "cell": h, "patches": list(geo),
            "half_model": half, "first_layer_m": y1st, "settings": asdict(s)}
    (case / "mesh_info.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    return info


def _control(case: Path, app: str, iterations: int, functions: str, write_interval: Optional[int] = None) -> None:
    (case / "system/controlDict").write_text(
        _header("dictionary", "controlDict") +
        f"application     {app};\nstartFrom       latestTime;\nstartTime       0;\nstopAt          endTime;\n"
        f"endTime         {iterations};\ndeltaT          1;\nwriteControl    timeStep;\n"
        f"writeInterval   {max(write_interval or iterations, 1)};\npurgeWrite      1;\nwriteFormat     ascii;\n"
        "writePrecision  8;\nwriteCompression off;\ntimeFormat      general;\ntimePrecision   6;\n"
        "runTimeModifiable true;\n\n" + functions)


def _schemes(case: Path, final: bool = True, relax: Tuple[float, float, float] = (0.7, 0.3, 0.6),
             suffix: str = "") -> None:
    """Esquemas e solver. ``final=False`` é o arranque suave (upwind e
    relaxação baixa); ``relax`` = (U, p, k/ω) do final."""
    div_u = "bounded Gauss linearUpwind grad(U)" if final else "bounded Gauss upwind"
    (case / f"system/fvSchemes{suffix}").write_text(
        _header("dictionary", "fvSchemes") +
        "ddtSchemes { default steadyState; }\n"
        "gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }\n"
        "divSchemes\n{\n    default none;\n"
        f"    div(phi,U) {div_u};\n"
        "    div(phi,k) bounded Gauss upwind;\n    div(phi,omega) bounded Gauss upwind;\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n"
        "laplacianSchemes { default Gauss linear limited corrected 0.5; }\n"
        "interpolationSchemes { default linear; }\nsnGradSchemes { default limited corrected 0.5; }\n"
        "wallDist { method meshWave; }\n")
    ru, rp, rk = relax if final else (0.5, 0.2, 0.4)
    consistent = "yes" if final else "no"
    p_relax = f"    fields {{ p {rp}; }}\n" if not final or consistent == "no" else ""
    (case / f"system/fvSolution{suffix}").write_text(
        _header("dictionary", "fvSolution") +
        "solvers\n{\n    p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.05; }\n"
        "    Phi { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.01; }\n"
        "    \"(U|k|omega)\" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }\n}\n\n"
        "potentialFlow { nNonOrthogonalCorrectors 3; }\n\n"
        f"SIMPLE\n{{\n    nNonOrthogonalCorrectors 1;\n    consistent {consistent};\n"
        "    residualControl { p 1e-5; U 1e-6; \"(k|omega)\" 1e-6; }\n}\n\n"
        "relaxationFactors\n{\n" + p_relax + f"    equations {{ U {ru}; \"(k|omega)\" {rk}; }}\n}}\n")


def freestream(alpha: float, beta: float) -> np.ndarray:
    """Direção do escoamento livre no referencial da geometria (a do VLM)."""
    a, b = math.radians(alpha), math.radians(beta)
    return np.array([math.cos(a) * math.cos(b), math.sin(b), math.sin(a) * math.cos(b)])


def write_alpha_case(case: Path, mesh_case: Path, aircraft: Aircraft, alpha: float, s: Case3DSettings,
                     patches: Sequence[str] = ("aircraft",), ramp: Optional[int] = None,
                     relax: Tuple[float, float, float] = (0.7, 0.3, 0.6), iterations: Optional[int] = None,
                     cold: bool = True) -> None:
    """Caso de um ângulo: copia a malha e grava campos, física, funções e o
    ``Allrun`` (arranque suave + troca de esquema, ou só o final)."""
    case = Path(case)
    for sub in ("0", "system", "constant"):
        (case / sub).mkdir(parents=True, exist_ok=True)
    src = Path(mesh_case) / "constant/polyMesh"
    if src.is_dir():
        dst = case / "constant/polyMesh"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    a = math.radians(alpha)
    v = s.speed_ms
    d = freestream(alpha, s.beta) * v
    U = f"({d[0]:.8g} {d[1]:.8g} {d[2]:.8g})"
    k = 1.5 * (s.turbulence_intensity * v) ** 2
    omega = k / (s.nu * s.viscosity_ratio)
    walls = list(patches)
    wall_re = "\"(" + "|".join(walls) + ")\""
    sym = "    symmetry { type symmetryPlane; }\n" if s.half_model else ""

    def fld(name, cls, dims, internal, wall, inlet, outlet, far):
        return (_header(cls, name, "0") + f"dimensions {dims};\n\ninternalField {internal};\n\n"
                "boundaryField\n{\n" + f"    {wall_re} {{ {wall} }}\n    inlet {{ {inlet} }}\n"
                f"    outlet {{ {outlet} }}\n    farfield {{ {far} }}\n" + sym + "}\n")

    io_k = f"type inletOutlet; inletValue uniform {k:.6g}; value uniform {k:.6g};"
    io_w = f"type inletOutlet; inletValue uniform {omega:.6g}; value uniform {omega:.6g};"
    files = {
        "U": fld("U", "volVectorField", "[0 1 -1 0 0 0 0]", f"uniform {U}", "type noSlip;",
                 f"type fixedValue; value uniform {U};", f"type inletOutlet; inletValue uniform (0 0 0); value uniform {U};",
                 f"type freestreamVelocity; freestreamValue uniform {U}; value uniform {U};"),
        "p": fld("p", "volScalarField", "[0 2 -2 0 0 0 0]", "uniform 0", "type zeroGradient;", "type zeroGradient;",
                 "type fixedValue; value uniform 0;", "type freestreamPressure; freestreamValue uniform 0; value uniform 0;"),
        "k": fld("k", "volScalarField", "[0 2 -2 0 0 0 0]", f"uniform {k:.6g}",
                 f"type kqRWallFunction; value uniform {k:.6g};", f"type fixedValue; value uniform {k:.6g};", io_k, io_k),
        "omega": fld("omega", "volScalarField", "[0 0 -1 0 0 0 0]", f"uniform {omega:.6g}",
                     f"type omegaWallFunction; value uniform {omega:.6g};",
                     f"type fixedValue; value uniform {omega:.6g};", io_w, io_w),
        "nut": fld("nut", "volScalarField", "[0 2 -1 0 0 0 0]", "uniform 0", "type nutUSpaldingWallFunction; value uniform 0;",
                   "type calculated; value uniform 0;", "type calculated; value uniform 0;",
                   "type calculated; value uniform 0;"),
    }
    for name, text in files.items():
        (case / "0" / name).write_text(text)
    (case / "constant/transportProperties").write_text(
        _header("dictionary", "transportProperties", "constant") + f"transportModel Newtonian;\nnu {s.nu:.6g};\n")
    (case / "constant/turbulenceProperties").write_text(
        _header("dictionary", "turbulenceProperties", "constant")
        + "simulationType RAS;\nRAS\n{\n    RASModel kOmegaSST;\n    turbulence on;\n    printCoeffs on;\n}\n")
    (case / "constant/momentumTransport").write_text(
        _header("dictionary", "momentumTransport", "constant")
        + "simulationType RAS;\nRAS\n{\n    model kOmegaSST;\n    turbulence on;\n    printCoeffs on;\n}\n")
    lift = f"({-math.sin(a):.8g} 0 {math.cos(a):.8g})"
    drag = f"({d[0] / v:.8g} {d[1] / v:.8g} {d[2] / v:.8g})"
    aref = (0.5 if s.half_model else 1.0) * aircraft.reference_area

    def fc(name, plist):
        return (f"    {name}\n    {{\n        type forceCoeffs;\n        libs (\"libforces.so\");\n"
                "        writeControl timeStep;\n        writeInterval 1;\n"
                f"        patches ({' '.join(plist)});\n        rho rhoInf;\n        rhoInf 1.225;\n"
                f"        liftDir {lift};\n        dragDir {drag};\n"
                f"        CofR ({aircraft.cg_x:.6g} 0 {aircraft.cg_z:.6g});\n        pitchAxis (0 1 0);\n"
                f"        magUInf {v:.6g};\n        lRef {aircraft.reference_chord:.6g};\n"
                f"        Aref {aref:.6g};\n    }}\n")

    funcs = fc("forceCoeffs", walls)
    if len(walls) > 1:
        funcs += "".join(fc(f"forceCoeffs_{p}", [p]) for p in walls)
    funcs += ("    yPlus\n    {\n        type yPlus;\n        libs (\"libfieldFunctionObjects.so\");\n"
              "        writeControl writeTime;\n    }\n")
    if s.sample_cp:
        surfs = "".join(f"            {p} {{ type patch; patches ({p}); interpolate false; }}\n" for p in walls)
        funcs += ("    surfaces\n    {\n        type surfaces;\n        libs (\"libsampling.so\");\n"
                  "        writeControl writeTime;\n        surfaceFormat raw;\n        fields (p);\n"
                  "        surfaces\n        (\n" + surfs + "        );\n    }\n")
    n_it = int(iterations or s.iterations)
    (case / "system" / "functions").write_text("functions\n{\n" + funcs + "}\n", encoding="utf-8")
    _control(case, "simpleFoam", n_it, "functions\n{\n" + funcs + "}\n")
    _schemes(case, final=True, relax=relax)
    _schemes(case, final=True, relax=relax, suffix=".final")
    ramp_n = s.ramp_iterations if ramp is None else int(ramp)
    if ramp_n > 0:
        _schemes(case, final=False, suffix=".ramp")
    if int(s.procs) > 1:
        (case / "system/decomposeParDict").write_text(
            _header("dictionary", "decomposeParDict") + f"numberOfSubdomains {int(s.procs)};\nmethod scotch;\n")
    write_allrun(case, s, ramp_n, n_it, cold)
    (case / "case_info.json").write_text(json.dumps({"alpha": alpha, "beta": s.beta, "ramp": ramp_n,
                                                     "relax": list(relax), "iterations": n_it}), encoding="utf-8")


def write_allrun(case: Path, s: Case3DSettings, ramp_n: int, n_it: int, cold: bool, resume: bool = False) -> None:
    """``Allrun``: potencial (só do zero), decomposição, arranque suave com troca
    de esquema em tempo de execução e o restante até ``n_it``."""
    case = Path(case)
    solve = (f"mpirun --oversubscribe -np {int(s.procs)} simpleFoam -parallel" if int(s.procs) > 1 else "simpleFoam")
    lines = ["#!/bin/bash", "rm -f run.done"]
    if cold and not resume:
        lines.append("(potentialFoam -writep > log.potentialFoam 2>&1 || potentialFoam > log.potentialFoam 2>&1 || true)")
        lines.append("rm -f 0/phi")
    if int(s.procs) > 1:
        lines.append("rm -rf processor*; decomposePar -force" + (" -latestTime" if resume else "")
                     + " > log.decomposePar 2>&1 || exit 13")
    if ramp_n > 0 and not resume:
        lines += ["cp system/fvSchemes.ramp system/fvSchemes; cp system/fvSolution.ramp system/fvSolution",
                  f"sed -i 's/^endTime .*/endTime         {ramp_n};/' system/controlDict",
                  f"{solve} > log.simpleFoam 2>&1",
                  "cp system/fvSchemes.final system/fvSchemes; cp system/fvSolution.final system/fvSolution",
                  f"sed -i 's/^endTime .*/endTime         {n_it};/' system/controlDict",
                  f"{solve} >> log.simpleFoam 2>&1"]
    else:
        lines.append(f"{solve} {'>>' if resume else '>'} log.simpleFoam 2>&1")
    if int(s.procs) > 1:
        lines.append("reconstructPar -latestTime > log.reconstructPar 2>&1")
    lines.append("echo ok > run.done")
    (case / "Allrun").write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_resume(case: Path, s: Case3DSettings, relax: Tuple[float, float, float], n_it: int) -> None:
    """Retomada do próprio caso (do último instante) com outra relaxação."""
    case = Path(case)
    funcs = (case / "system" / "functions").read_text(encoding="utf-8")
    _control(case, "simpleFoam", n_it, funcs)
    _schemes(case, final=True, relax=relax)
    _schemes(case, final=True, relax=relax, suffix=".final")
    write_allrun(case, s, 0, n_it, cold=False, resume=True)


def continuation_sequence(alphas: Sequence[float], start: float) -> List[Tuple[float, Optional[float]]]:
    """Ordem dos ângulos e o vizinho de onde cada um parte (``None`` = do zero)."""
    al = sorted(set(float(a) for a in alphas))
    if not al:
        return []
    first = min(al, key=lambda a: (abs(a - start), a))
    k = al.index(first)
    seq: List[Tuple[float, Optional[float]]] = [(first, None)]
    for i in range(k + 1, len(al)):
        seq.append((al[i], al[i - 1]))
    for i in range(k - 1, -1, -1):
        seq.append((al[i], al[i + 1]))
    return seq


def warm_start(case: Path, source: Path) -> List[str]:
    """Campo interno do último instante de ``source`` como condição inicial."""
    from flow.openfoam import _internal_field_block, latest_time_dir

    src = latest_time_dir(Path(source))
    if src is None:
        return []
    copied = []
    for name in FIELDS:
        target, origin = Path(case) / "0" / name, src / name
        if not target.is_file() or not origin.is_file():
            continue
        block = _internal_field_block(origin.read_text(encoding="utf-8", errors="replace"))
        text = target.read_text(encoding="utf-8")
        old = _internal_field_block(text)
        if block and old:
            target.write_text(text.replace(old, block, 1), encoding="utf-8")
            copied.append(name)
    if {"U", "p"} <= set(copied):
        (Path(case) / "warm_from.txt").write_text(str(source), encoding="utf-8")
        return copied
    return []


# --------------------------------------------------------------------------- #
def read_coeffs(case: Path, name: str = "forceCoeffs") -> Dict[str, np.ndarray]:
    base = Path(case) / "postProcessing" / name
    files = sorted(base.glob("*/coefficient.dat")) + sorted(base.glob("*/forceCoeffs.dat"))
    if not files:
        raise FileNotFoundError(f"sem {name} em {case}")
    header: List[str] = []
    rows: List[List[float]] = []
    for f in files:                          # arranque + continuação podem gravar em 0/ e em <ramp>/
        for line in f.read_text().splitlines():
            if line.startswith("#"):
                tok = line[1:].split()
                if tok and tok[0] == "Time":
                    header = tok
                continue
            parts_ = line.split()
            if parts_:
                try:
                    rows.append([float(x) for x in parts_])
                except ValueError:
                    continue
    if not header or not rows:
        raise ValueError(f"{name} vazio em {case}")
    data = np.asarray(sorted(rows, key=lambda r: r[0]))
    return {h: data[:, k] for k, h in enumerate(header) if k < data.shape[1]}


def _window(co: Dict[str, np.ndarray]) -> int:
    return max(1, min(100, len(co.get("Cl", [])) // 5))


def read_yplus(case: Path) -> Dict[str, Tuple[float, float]]:
    """``patch → (médio, máximo)`` do último instante do ``yPlus``."""
    out: Dict[str, Tuple[float, float]] = {}
    for f in sorted((Path(case) / "postProcessing" / "yPlus").glob("*/yPlus.dat")):
        for line in f.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            tok = line.split()
            if len(tok) >= 5:
                try:
                    out[tok[1]] = (float(tok[4]), float(tok[3]))
                except ValueError:
                    continue
    return out


def read_surface_pressure(case: Path, patch: str) -> Optional[np.ndarray]:
    """Pontos ``(x, y, z, p)`` da pressão no patch (formato raw do ``surfaces``)."""
    base = Path(case) / "postProcessing" / "surfaces"
    if not base.is_dir():
        return None
    cands = [f for f in base.rglob("*.raw") if patch in f.as_posix() and ("p" in f.stem.split("_") or
                                                                        f.stem in ("p", f"p_{patch}"))]
    if not cands:
        return None
    best = max(cands, key=lambda f: float(re.findall(r"/(\d+(?:\.\d+)?)/", "/" + f.relative_to(base).as_posix())[0])
               if re.findall(r"/(\d+(?:\.\d+)?)/", "/" + f.relative_to(base).as_posix()) else 0.0)
    rows = []
    for line in best.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        tok = line.split()
        if len(tok) >= 4:
            try:
                rows.append([float(t) for t in tok[:4]])
            except ValueError:
                continue
    return np.array(rows) if rows else None


def section_cp(pressure: np.ndarray, surface, y: float, speed: float, band: float):
    """``(x/c, Cp, extradorso?)`` dos pontos da superfície perto da estação ``y``."""
    from aircraft.export3d import _interp

    chord, offset, twist, *_ = _interp(surface, abs(y))
    x_le = surface.position[0] + offset
    sel = np.abs(np.abs(pressure[:, 1]) - abs(y)) < band
    if sel.sum() < 6:
        return None
    pts = pressure[sel]
    xc = (pts[:, 0] - x_le) / chord
    t = math.radians(surface.incidence + twist)
    zc = surface.position[2] - (pts[:, 0] - x_le) * math.tan(t)
    upper = pts[:, 2] > zc
    cp = pts[:, 3] / (0.5 * speed ** 2)
    order = np.argsort(xc)
    return xc[order], cp[order], upper[order]


def check_mesh_quality(case: Path) -> Dict[str, object]:
    """Resumo do ``log.checkMesh``."""
    out: Dict[str, object] = {}
    log = Path(case) / "log.checkMesh"
    if not log.is_file():
        return out
    text = log.read_text(errors="replace")
    for key, pat in (("células", r"cells:\s+(\d+)"), ("não ortogonalidade máx [°]", r"Mesh non-orthogonality Max:\s*([\d.eE+-]+)"),
                     ("assimetria máx", r"Max skewness = ([\d.eE+-]+)"),
                     ("razão de aspecto máx", r"Max aspect ratio = ([\d.eE+-]+)")):
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r"Failed (\d+) mesh checks", text)
    out["checkMesh"] = "OK" if "Mesh OK" in text else (f"{m.group(1)} verificações falharam" if m else "sem veredito")
    return out


# --------------------------------------------------------------------------- #
@dataclass
class Point3D:
    alpha: float
    cl: float = float("nan")
    cd: float = float("nan")
    cm: float = float("nan")
    cs: float = float("nan")                 # força lateral (modelo inteiro)
    cm_yaw: float = float("nan")
    iterations: int = 0
    status: str = ""
    warm_from: Optional[float] = None
    retried: bool = False
    by_patch: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    yplus: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    history: Dict[str, List[float]] = field(default_factory=dict)

    def to_row(self) -> Dict[str, object]:
        row = {"α [°]": self.alpha, "CL": self.cl, "CD": self.cd, "Cm (CG)": self.cm,
               "iterações": self.iterations, "partida": "do zero" if self.warm_from is None
               else f"de {self.warm_from:g}°", "situação": self.status}
        if math.isfinite(self.cs):
            row["CY"] = self.cs
        return row


@dataclass
class CFD3DResult:
    folder: Path
    points: List[Point3D] = field(default_factory=list)
    mesh_info: Dict[str, object] = field(default_factory=dict)
    mesh_quality: Dict[str, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    vlm: Optional[object] = None             # polar 3D do programa, para comparar
    cp_sections: List[Tuple[str, float, np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    cp_alpha: float = float("nan")
    panel_sections: List[Tuple[str, float, np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    gci: Dict[str, Dict[str, float]] = field(default_factory=dict)
    gci_levels: List[Dict[str, float]] = field(default_factory=list)
    beta: float = 0.0

    def summary(self) -> Dict[str, object]:
        ok = [p for p in self.points if math.isfinite(p.cl)]
        out: Dict[str, object] = {"Pasta dos casos": str(self.folder),
                                  "Modelo": "meio modelo (simetria)" if self.mesh_info.get("half_model", True)
                                  else f"inteiro, β = {self.beta:g}°",
                                  "Malha de fundo [células]": " × ".join(str(n) for n in self.mesh_info.get("background", [])),
                                  "Ângulos resolvidos": f"{len(ok)} de {len(self.points)}"}
        y1 = self.mesh_info.get("first_layer_m")
        if isinstance(y1, (int, float)) and math.isfinite(y1):
            out["Primeira camada [mm]"] = 1000 * float(y1)
        for k, v in self.mesh_quality.items():
            out[f"Malha: {k}"] = v
        if len(ok) >= 2:
            a = np.array([p.alpha for p in ok])
            out["CLα (CFD) [/°]"] = float(np.polyfit(a, [p.cl for p in ok], 1)[0])
            out["Cmα (CFD) [/°]"] = float(np.polyfit(a, [p.cm for p in ok], 1)[0])
        for p in ok:
            txt = f"CL {p.cl:.4f} · CD {p.cd:.4f} · Cm {p.cm:+.4f}"
            if math.isfinite(p.cs):
                txt += f" · CY {p.cs:+.4f}"
            out[f"α = {p.alpha:g}°"] = txt + (" (retomado)" if p.retried else "")
            if p.yplus:
                out[f"y⁺ médio/máx a {p.alpha:g}°"] = ", ".join(f"{k} {v[0]:.0f}/{v[1]:.0f}" for k, v in p.yplus.items())
        for key, g in self.gci.items():
            gc = g.get("gci21", float("nan"))
            out[f"GCI {key}"] = (f"{100 * gc:.2f} % (extrapolado {g.get('phi_ext', float('nan')):.4f})"
                                 if math.isfinite(gc) else g.get("convergence", "indefinido"))
        return out


def default_runner(launcher: str, bashrc: str, timeout: float = 6 * 3600.0,
                   cancelled: Callable[[], bool] = lambda: False,
                   on_tick: Optional[Callable[[Path, str], None]] = None):
    """Roda um script (``Allmesh``/``Allrun``) no caso com o ambiente do OpenFOAM."""
    from flow.openfoam import _NO_WINDOW, _case_path, _shell, stop_solver

    def run(case: Path, script: str) -> int:
        path = _case_path(case, launcher)
        cmd = (f"source '{bashrc}' >/dev/null 2>&1; cd '{path}' || exit 11; echo $$ > solver.pid; "
               f"exec bash ./{script} > log.{script} 2>&1")
        proc = subprocess.Popen(_shell(cmd, launcher), creationflags=_NO_WINDOW)
        t0 = time.time()
        while proc.poll() is None:
            if cancelled() or time.time() - t0 > timeout:
                stop_solver(case, launcher)
                proc.kill()
                return -1
            if on_tick is not None:
                try:
                    on_tick(case, script)
                except Exception:  # noqa: BLE001 - o acompanhamento nunca derruba a rodada
                    pass
            time.sleep(1.0)
        return proc.returncode

    return run


def live_status(case: Path) -> Dict[str, object]:
    """Iteração, resíduos e histórico de CL do caso em andamento."""
    from flow.openfoam import log_status

    st = dict(log_status(case))
    try:
        co = read_coeffs(case)
        st["cl_hist"] = co["Cl"].tolist()[-3000:]
        st["it_hist"] = co["Time"].tolist()[-3000:]
    except (FileNotFoundError, ValueError, KeyError):
        pass
    return st


def foam_fatal(case: Path) -> str:
    """Primeira linha útil do erro fatal do OpenFOAM nos logs do caso."""
    for name in ("log.simpleFoam", "log.potentialFoam", "log.Allrun"):
        try:
            text = (Path(case) / name).read_text(errors="replace")
        except OSError:
            continue
        k = text.find("FOAM FATAL")
        if k < 0:
            continue
        lines = [ln.strip() for ln in text[k:].splitlines()[1:8] if ln.strip()]
        return f"{name}: {lines[0][:200]}" if lines else name
    return ""


def _finish_point(case: Path, pt: Point3D, patches: Sequence[str], code: int, res: CFD3DResult) -> bool:
    """Lê os coeficientes; ``True`` se o CL ainda oscila (pede retomada)."""
    try:
        co = read_coeffs(case)
    except (FileNotFoundError, ValueError) as exc:
        pt.status = f"sem coeficientes ({exc})"
        fatal = foam_fatal(case)
        if fatal:
            pt.status = f"o OpenFOAM parou: {fatal}"
        return False
    n = _window(co)
    pt.cl = float(np.mean(co["Cl"][-n:]))
    pt.cd = float(np.mean(co["Cd"][-n:]))
    cm_key = "CmPitch" if "CmPitch" in co else ("Cm" if "Cm" in co else None)
    pt.cm = float(np.mean(co[cm_key][-n:])) if cm_key else float("nan")
    if "Cs" in co:
        pt.cs = float(np.mean(co["Cs"][-n:]))
    if "CmYaw" in co:
        pt.cm_yaw = float(np.mean(co["CmYaw"][-n:]))
    pt.iterations = int(co["Time"][-1]) if "Time" in co else 0
    pt.history = {"it": co["Time"].tolist()[::max(1, len(co["Time"]) // 600)],
                  "cl": co["Cl"].tolist()[::max(1, len(co["Time"]) // 600)]}
    pt.status = "convergido" if code == 0 else f"interrompido (código {code})"
    if len(patches) > 1:
        for p in patches:
            try:
                c = read_coeffs(case, f"forceCoeffs_{p}")
                m = _window(c)
                ck = "CmPitch" if "CmPitch" in c else "Cm"
                pt.by_patch[p] = (float(np.mean(c["Cl"][-m:])), float(np.mean(c["Cd"][-m:])),
                                  float(np.mean(c[ck][-m:])) if ck in c else float("nan"))
            except (FileNotFoundError, ValueError, KeyError):
                continue
    pt.yplus = read_yplus(case)
    return n > 3 and float(np.std(co["Cl"][-n:])) > 0.02 * max(abs(pt.cl), 0.05)


def run_cfd3d(aircraft: Aircraft, workdir: Path | str, settings: Case3DSettings, folder=None,
              runner: Optional[Callable[[Path, str], int]] = None, launcher: str = "auto",
              bashrc: Optional[str] = None, cancelled: Callable[[], bool] = lambda: False,
              progress: Optional[Callable[[str], None]] = None, reuse_mesh: bool = True,
              live: Optional[Callable[[Dict[str, object]], None]] = None, gci: bool = False,
              gci_alpha: float = 4.0) -> CFD3DResult:
    """Malha uma vez, roda os ângulos em continuação e lê os resultados."""
    settings.validate()
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    res = CFD3DResult(root, beta=settings.beta)
    current = {"alpha": None}

    def tick(case: Path, script: str) -> None:
        if live is not None and script == "Allrun":
            st = live_status(case)
            st["alpha"] = current["alpha"]
            live(st)

    if runner is None:
        from flow.openfoam import check_openfoam, find_bashrc, resolve_launcher

        launcher = resolve_launcher(launcher)
        bashrc = bashrc or find_bashrc(launcher)
        ok, msg = check_openfoam(launcher, bashrc)
        if not ok:
            raise RuntimeError(f"OpenFOAM indisponível: {msg}")
        runner = default_runner(launcher, bashrc, cancelled=cancelled, on_tick=tick)

    def mesh(folder_: Path, cpc: Optional[float]) -> Dict[str, object]:
        signature = json.dumps({"plane": aircraft.to_dict(), "cpc": cpc,
                                "s": {k: v for k, v in asdict(settings).items()
                                      if k not in ("alphas", "iterations", "procs", "ramp_iterations", "continuation",
                                                   "start_alpha", "oscillation_retry", "sample_cp")}},
                               sort_keys=True, default=str)
        sig_file = folder_ / "signature.json"
        if (reuse_mesh and sig_file.is_file() and sig_file.read_text(encoding="utf-8") == signature
                and (folder_ / "mesh.done").is_file()):
            if progress:
                progress(f"Malha reaproveitada ({folder_.name})")
            return json.loads((folder_ / "mesh_info.json").read_text(encoding="utf-8"))
        if folder_.exists():
            shutil.rmtree(folder_)
        info = write_mesh_case(folder_, aircraft, settings, folder, cells_per_chord=cpc)
        if progress:
            tag = "" if folder_.name == "malha" else f" {folder_.name}"
            progress(f"Gerando a malha{tag} (blockMesh + snappyHexMesh)")
        code = runner(folder_, "Allmesh")
        if code != 0 or not (folder_ / "mesh.done").is_file():
            raise RuntimeError(f"A malha falhou (código {code}); veja os logs em {folder_}.")
        sig_file.write_text(signature, encoding="utf-8")
        return info

    mesh_case = root / "malha"
    res.mesh_info = mesh(mesh_case, None)
    res.mesh_quality = check_mesh_quality(mesh_case)
    patches = list(res.mesh_info.get("patches") or ["aircraft"])
    if str(res.mesh_quality.get("checkMesh", "OK")).endswith("falharam"):
        res.warnings.append(f"checkMesh: {res.mesh_quality['checkMesh']}; os resultados podem ser afetados "
                            "(veja log.checkMesh).")
    seq = continuation_sequence(settings.alphas, settings.start_alpha) if settings.continuation else \
        [(a, None) for a in sorted(settings.alphas)]
    cases: Dict[float, Path] = {}
    for alpha, src in seq:
        if cancelled():
            break
        case = root / f"a{alpha:+05.1f}"
        if case.exists():
            shutil.rmtree(case)
        warm = src is not None and src in cases and (cases[src] / "run.done").is_file()
        write_alpha_case(case, mesh_case, aircraft, alpha, settings, patches, ramp=0 if warm else None, cold=not warm)
        pt = Point3D(alpha)
        if warm:
            if warm_start(case, cases[src]):
                pt.warm_from = src
            else:
                # Vizinho sem campo gravado: parte do zero, com arranque suave.
                write_allrun(case, settings, settings.ramp_iterations, settings.iterations, cold=True)
        current["alpha"] = alpha
        if progress:
            progress(f"simpleFoam em α = {alpha:g}°" + (f" (partindo de {src:g}°)" if pt.warm_from is not None else ""))
        code = runner(case, "Allrun")
        oscill = _finish_point(case, pt, patches, code, res)
        if oscill and settings.oscillation_retry and not cancelled():
            # Retoma do próprio campo com relaxação menor e mais iterações.
            more = int(settings.iterations * 0.75)
            prepare_resume(case, settings, (0.5, 0.2, 0.4), pt.iterations + more)
            if progress:
                progress(f"α = {alpha:g}°: CL oscilando, retomando com relaxação menor")
            code = runner(case, "Allrun")
            pt.retried = True
            oscill = _finish_point(case, pt, patches, code, res)
            pt.status += " (retomado)"
        if oscill:
            res.warnings.append(f"α = {alpha:g}°: CL ainda oscilando no fim (média da janela final usada).")
        cases[alpha] = case
        res.points.append(pt)
    res.points.sort(key=lambda p: p.alpha)
    for p in res.points:
        for patch, (mean, mx) in p.yplus.items():
            if settings.target_yplus > 0 and (mean > 3 * settings.target_yplus or mean < 0.3 * settings.target_yplus):
                res.warnings.append(f"y⁺ médio de {mean:.0f} em {patch} a α = {p.alpha:g}° (alvo "
                                    f"{settings.target_yplus:g}): ajuste o y⁺ alvo ou o número de camadas.")
                break
    # Cp nas seções da asa, no ângulo mais perto de 4°.
    if settings.sample_cp and res.points:
        ref = min((p for p in res.points if math.isfinite(p.cl)), key=lambda p: abs(p.alpha - 4.0), default=None)
        if ref is not None:
            wing_patch = patch_name(aircraft.wing.name)
            pr = read_surface_pressure(cases[ref.alpha], wing_patch)
            if pr is not None:
                span = aircraft.wing.sections[-1].y
                res.cp_alpha = ref.alpha
                for name, f in (("raiz", 0.15), ("meia semienvergadura", 0.5), ("perto da ponta", 0.85)):
                    sec = section_cp(pr, aircraft.wing, f * span, settings.speed_ms, 0.03 * span)
                    if sec is not None:
                        res.cp_sections.append((name, f * span, *sec))
    if gci and not cancelled():
        res.gci, res.gci_levels = _gci_study(aircraft, root, settings, folder, runner, mesh, gci_alpha, patches,
                                             progress, cancelled)
    (root / "resultado.json").write_text(json.dumps([{k: v for k, v in asdict(p).items() if k != "history"}
                                                     for p in res.points], indent=2, default=float), encoding="utf-8")
    return res


def _gci_study(aircraft, root: Path, s: Case3DSettings, folder, runner, mesh_fn, alpha: float, patches, progress,
               cancelled):
    """Mesmo α em três malhas de fundo (razão 1,5) e o GCI de Roache."""
    from flow.cfd_gci import apparent_order

    levels = []
    ratio = 1.5
    for k, f in enumerate((1.0 / ratio, 1.0, ratio)):
        if cancelled():
            break
        cpc = s.background_cells_per_chord * f
        mfold = root / "gci" / f"malha_{k + 1}"
        info = mesh_fn(mfold, cpc)
        case = root / "gci" / f"a{alpha:+05.1f}_m{k + 1}"
        if case.exists():
            shutil.rmtree(case)
        write_alpha_case(case, mfold, aircraft, alpha, s, list(info.get("patches") or patches))
        if progress:
            progress(f"GCI: α = {alpha:g}° na malha {k + 1} de 3")
        code = runner(case, "Allrun")
        pt = Point3D(alpha)
        _finish_point(case, pt, patches, code, CFD3DResult(root))
        q = check_mesh_quality(mfold)
        cells = float(q.get("células", 0.0) or 0.0)
        if cells <= 0:
            bg = info.get("background", [1, 1, 1])
            cells = float(np.prod(bg))
        levels.append({"nível": k + 1, "células": cells, "CL": pt.cl, "CD": pt.cd, "Cm": pt.cm})
    out: Dict[str, Dict[str, float]] = {}
    if len(levels) == 3:
        trio = levels[::-1]
        h = [cells ** (-1.0 / 3.0) for cells in (lv["células"] for lv in trio)]
        for key in ("CL", "CD", "Cm"):
            out[key] = apparent_order([lv[key] for lv in trio], h)
    return out, levels


# --------------------------------------------------------------------------- #
def figures(res: CFD3DResult, out_dir) -> List[Path]:
    from matplotlib.figure import Figure

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
    ok = [p for p in res.points if math.isfinite(p.cl)]
    paths: List[Path] = []
    fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
    a1, a2, a3 = fig.subplots(1, 3)
    if res.vlm is not None:
        al = [p.alpha for p in res.vlm.points]
        a1.plot(al, [p.cl for p in res.vlm.points], "-", color=cols[0], label="VLM + 2D (programa)")
        a2.plot([p.cd for p in res.vlm.points], [p.cl for p in res.vlm.points], "-", color=cols[0])
        a3.plot(al, [p.cm for p in res.vlm.points], "-", color=cols[0])
    if ok:
        a = [p.alpha for p in ok]
        a1.plot(a, [p.cl for p in ok], "o", color=cols[1], label="CFD 3D (k-ω SST)")
        a2.plot([p.cd for p in ok], [p.cl for p in ok], "o", color=cols[1])
        a3.plot(a, [p.cm for p in ok], "o", color=cols[1])
    for ax, (xl, yl) in zip((a1, a2, a3), (("α [°]", "CL"), ("CD", "CL"), ("α [°]", "Cm (CG)"))):
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    a1.legend(fontsize=7)
    fig.suptitle("Aeronave completa: CFD 3D × VLM", fontsize=11)
    p = out / "cfd3d_polar.png"
    fig.savefig(p)
    paths.append(p)
    if ok and any(pt.by_patch for pt in ok):
        fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
        b1, b2 = fig.subplots(1, 2)
        names = sorted({k for pt in ok for k in pt.by_patch})
        width = 0.8 / max(len(names), 1)
        x = np.arange(len(ok))
        for i, nm in enumerate(names):
            b1.bar(x + i * width, [pt.by_patch.get(nm, (np.nan,) * 3)[0] for pt in ok], width, color=cols[i % 6],
                   label=nm)
            b2.bar(x + i * width, [pt.by_patch.get(nm, (np.nan,) * 3)[2] for pt in ok], width, color=cols[i % 6],
                   label=nm)
        for ax, yl in ((b1, "CL da parte"), (b2, "Cm da parte (CG)")):
            ax.set_xticks(x + 0.4 - width / 2)
            ax.set_xticklabels([f"{pt.alpha:g}°" for pt in ok])
            ax.set_ylabel(yl)
            ax.axhline(0, color="#000000", lw=0.6)
            ax.grid(alpha=0.3, axis="y")
            ax.legend(fontsize=7)
        fig.suptitle("Contribuição de cada superfície", fontsize=11)
        p = out / "cfd3d_partes.png"
        fig.savefig(p)
        paths.append(p)
    if ok and any(pt.history for pt in ok):
        fig = Figure(figsize=(12, 3.6), dpi=130, layout="constrained")
        ax = fig.subplots()
        for i, pt in enumerate(ok):
            if pt.history:
                ax.plot(pt.history["it"], pt.history["cl"], color=cols[i % 6], lw=1.0,
                        label=f"α = {pt.alpha:g}°" + (f" (de {pt.warm_from:g}°)" if pt.warm_from is not None else ""))
        ax.set_xlabel("iteração")
        ax.set_ylabel("CL")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=3)
        ax.set_title("Convergência do CL (arranque suave e continuação)", fontsize=10)
        p = out / "cfd3d_convergencia.png"
        fig.savefig(p)
        paths.append(p)
    if res.cp_sections:
        fig = Figure(figsize=(12, 3.8), dpi=130, layout="constrained")
        axes = np.atleast_1d(fig.subplots(1, len(res.cp_sections)))
        for ax, (name, y, xc, cp, up) in zip(axes, res.cp_sections):
            ax.plot(xc[up], cp[up], ".", ms=3, color=cols[0], label="CFD extradorso")
            ax.plot(xc[~up], cp[~up], ".", ms=3, color=cols[1], label="CFD intradorso")
            pan = next((s for s in res.panel_sections if s[0] == name), None)
            if pan is not None:
                _n, _y, pxc, pcp, pup = pan
                ax.plot(pxc[pup], pcp[pup], "-", color=cols[0], lw=1, alpha=0.7, label="painéis 3D")
                ax.plot(pxc[~pup], pcp[~pup], "-", color=cols[1], lw=1, alpha=0.7)
            ax.invert_yaxis()
            ax.set_xlabel("x/c")
            ax.set_ylabel("Cp")
            ax.set_title(f"Asa, {name} (y = {y:.3f} m), α = {res.cp_alpha:g}°", fontsize=9)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        p = out / "cfd3d_cp.png"
        fig.savefig(p)
        paths.append(p)
    if res.gci_levels:
        fig = Figure(figsize=(12, 3.6), dpi=130, layout="constrained")
        axs = fig.subplots(1, 3)
        n = [lv["células"] for lv in res.gci_levels]
        for ax, key, c in zip(axs, ("CL", "CD", "Cm"), cols):
            ax.plot(n, [lv[key] for lv in res.gci_levels], "o-", color=c)
            ext = res.gci.get(key, {}).get("phi_ext", float("nan"))
            if math.isfinite(ext):
                ax.axhline(ext, color="#777777", ls="--", lw=1, label="extrapolado")
                ax.legend(fontsize=7)
            ax.set_xscale("log")
            ax.set_xlabel("células")
            ax.set_title(key, fontsize=10)
            ax.grid(alpha=0.3)
        fig.suptitle("Convergência de malha do CFD 3D (GCI)", fontsize=11)
        p = out / "cfd3d_gci.png"
        fig.savefig(p)
        paths.append(p)
    return paths
