"""Projeto completo num arquivo só (``.fgproj``).

O projeto normal é um YAML com a aeronave dentro e, ao lado, o arquivo de
análises (``_analises.fgres``); os perfis ficam nas pastas de entrada. Para
levar o projeto para outra máquina ou mandar para alguém, o ``.fgproj`` junta
tudo num zip:

``projeto.yaml``
    A configuração, com a pasta de entrada apontando para ``inputs/``.
``projeto_analises.fgres``
    Os resultados salvos, se houver.
``inputs/<subpasta>/*.dat``
    Os perfis das pastas de entrada (sem as quarentenas ``_com_erro`` e
    ``_duplicados``).
``arquivos/``
    O perfil ativo, quando é um arquivo, o YAML da aeronave e os arquivos da
    hélice, cada um com o caminho reescrito na configuração.
``manifesto.json``
    Formato, versão e data.

Ao abrir, o zip é extraído numa pasta ao lado do arquivo e os caminhos
relativos viram absolutos para essa pasta.
"""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Tuple

FORMAT = "foilguard-projeto"
VERSION = 1
SUFFIX = ".fgproj"
CONFIG_NAME = "projeto.yaml"
RESULTS_NAME = "projeto_analises.fgres"
_SKIP_DIRS = {"_com_erro", "_duplicados", "__pycache__"}
_INPUT_EXT = {".dat", ".txt", ".csv", ".yaml", ".yml", ".json"}


def _files_attr(config: Any):
    prop = config.performance.propulsion
    return [(prop, "apc_file"), (prop, "blade_file"), (config.performance, "aircraft_file")]


def pack(config: Any, dest: Path | str, results_file: Optional[Path | str] = None,
         base: Optional[Path | str] = None) -> Path:
    """Grava o projeto completo em ``dest`` (``.fgproj``)."""
    dest = Path(dest)
    if dest.suffix.lower() != SUFFIX:
        dest = dest.with_suffix(SUFFIX)
    base = Path(base) if base else Path.cwd()
    cfg = config.copy()

    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else base / q

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        inputs = resolve(cfg.runtime.inputs_dir)
        n_inputs = 0
        if inputs.is_dir():
            for f in sorted(inputs.rglob("*")):
                rel = f.relative_to(inputs)
                if not f.is_file() or f.suffix.lower() not in _INPUT_EXT or _SKIP_DIRS & set(rel.parts):
                    continue
                z.write(f, str(PurePosixPath("inputs", *rel.parts)))
                n_inputs += 1
        cfg.runtime.inputs_dir = "inputs"

        used = set()

        def add_file(p: str) -> str:
            src = resolve(p)
            name = src.name
            k = 1
            while name in used:
                name = f"{src.stem}_{k}{src.suffix}"
                k += 1
            used.add(name)
            z.write(src, f"arquivos/{name}")
            return f"arquivos/{name}"

        active = str(cfg.project.active_airfoil or "")
        if active and resolve(active).is_file():
            cfg.project.active_airfoil = add_file(active)
        for obj, attr in _files_attr(cfg):
            p = str(getattr(obj, attr, "") or "")
            if p and resolve(p).is_file():
                setattr(obj, attr, add_file(p))

        import yaml

        z.writestr(CONFIG_NAME, yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True))
        has_results = bool(results_file) and Path(results_file).is_file()
        if has_results:
            z.write(results_file, RESULTS_NAME)
        z.writestr("manifesto.json", json.dumps({
            "formato": FORMAT, "versao": VERSION, "criado": time.strftime("%Y-%m-%d %H:%M:%S"),
            "projeto": cfg.project.name, "perfis": n_inputs, "analises": has_results,
        }, ensure_ascii=False, indent=2))
    tmp.replace(dest)
    return dest


def read_manifest(path: Path | str) -> dict:
    with zipfile.ZipFile(path) as z:
        try:
            data = json.loads(z.read("manifesto.json").decode("utf-8"))
        except KeyError as exc:
            raise ValueError("Não é um projeto do FoilGuard (sem manifesto).") from exc
    if data.get("formato") != FORMAT:
        raise ValueError("Não é um projeto do FoilGuard.")
    if int(data.get("versao", 0)) > VERSION:
        raise ValueError("Projeto feito numa versão mais nova do programa: atualize o FoilGuard.")
    return data


def default_folder(path: Path | str) -> Path:
    path = Path(path)
    return path.with_name(path.stem + "_projeto")


def unpack(path: Path | str, folder: Optional[Path | str] = None) -> Tuple[Path, dict]:
    """Extrai o ``.fgproj`` e devolve ``(caminho do YAML, manifesto)``."""
    path = Path(path)
    manifest = read_manifest(path)
    folder = Path(folder) if folder else default_folder(path)
    folder.mkdir(parents=True, exist_ok=True)
    root = folder.resolve()
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            target = (folder / info.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Caminho inválido dentro do projeto: {info.filename}")
            if info.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))

    from core.config import load_config

    cfg_path = folder / CONFIG_NAME
    cfg = load_config(cfg_path)
    cfg.runtime.inputs_dir = str(root / "inputs")
    active = str(cfg.project.active_airfoil or "")
    if active.startswith("arquivos/"):
        cfg.project.active_airfoil = str(root / active)
    for obj, attr in _files_attr(cfg):
        p = str(getattr(obj, attr, "") or "")
        if p.startswith("arquivos/"):
            setattr(obj, attr, str(root / p))
    cfg.save(cfg_path)
    return cfg_path, manifest
