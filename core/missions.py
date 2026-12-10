"""Carregamento de perfis de missão e mesclagem com a configuração base.

Uma missão é um conjunto **parcial** de parâmetros que sobrescreve apenas os
campos declarados, herdando todo o restante de ``default_config.yaml``. Isso
mantém as missões curtas e legíveis, e evita que uma missão desatualizada
carregue silenciosamente valores antigos de campos que ela não pretendia mudar.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from core.config import MISSIONS_PATH, AppConfig, ConfigError
from core.logging_setup import get_logger

logger = get_logger(__name__)

#: Chave reservada, que descreve a missão e não é mesclada na configuração.
DESCRIPTION_KEY = "descricao"


def load_missions(path: Optional[Path | str] = None) -> Dict[str, Dict[str, Any]]:
    """Carrega o catálogo de missões.

    Args:
        path: Arquivo YAML; padrão ``config/missions.yaml``.

    Returns:
        Dicionário ``nome -> definição``. Vazio se o arquivo não existir.
    """
    target = Path(path) if path else MISSIONS_PATH
    if not target.is_file():
        logger.warning("Catálogo de missões não encontrado em %s.", target)
        return {}
    try:
        data = yaml.safe_load(target.read_text("utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Erro ao ler {target}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{target}: o conteúdo deve ser um mapeamento de missões.")
    return data


def mission_names(missions: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Nomes das missões disponíveis, em ordem alfabética."""
    return sorted((missions if missions is not None else load_missions()).keys())


def mission_description(name: str, missions: Optional[Mapping[str, Any]] = None) -> str:
    """Descrição textual de uma missão."""
    catalog = missions if missions is not None else load_missions()
    entry = catalog.get(name) or {}
    return str(entry.get(DESCRIPTION_KEY, "")).strip()


def _declares_lift_floor(overlay: Mapping[str, Any]) -> bool:
    """Indica se a missão define explicitamente o piso de sustentação."""
    topsis = overlay.get("topsis")
    return isinstance(topsis, Mapping) and "min_reference_lift" in topsis


def apply_mission(
    config: AppConfig,
    name: str,
    missions: Optional[Mapping[str, Any]] = None,
) -> AppConfig:
    """Aplica uma missão sobre uma configuração, retornando uma nova instância.

    A mesclagem é **profunda** para dicionários e **substitutiva** para listas e
    escalares. O bloco ``topsis.metrics`` recebe tratamento especial: declarar
    métricas numa missão **substitui integralmente** o conjunto anterior, em vez
    de mesclar — do contrário, métricas do preset base sobreviveriam com pesos
    que a missão não pretendia manter.

    Args:
        config: Configuração base (não é modificada).
        name: Nome da missão.
        missions: Catálogo já carregado; recarrega do disco se omitido.

    Returns:
        Nova :class:`AppConfig` com a missão aplicada e validada.

    Raises:
        ConfigError: Se a missão não existir ou gerar configuração inválida.
    """
    catalog = missions if missions is not None else load_missions()
    if name not in catalog:
        available = ", ".join(mission_names(catalog)) or "(nenhuma)"
        raise ConfigError(f"Missão '{name}' não encontrada. Disponíveis: {available}")

    overlay = copy.deepcopy(dict(catalog[name]))
    overlay.pop(DESCRIPTION_KEY, None)

    base = config.to_dict()
    if _declares_metrics(overlay):
        base.setdefault("topsis", {})["metrics"] = {}

    merged = _deep_merge(base, overlay)
    result = AppConfig.from_dict(merged)

    # A missão declara a configuração aerodinâmica (asa, asa voadora, cauda…),
    # e é dela que sai o piso de sustentação de referência. Sem isto, uma
    # missão de asa voadora ficaria sem a barreira que impede um perfil que não
    # sustenta de vencer o ranking por ser extremo em outro critério.
    if not _declares_lift_floor(overlay):
        from core.presets import LIFT_FLOORS

        result.topsis.min_reference_lift = LIFT_FLOORS.get(
            result.topsis.configuration
        )

    result.validate()

    logger.info("Missão '%s' aplicada à configuração.", name)
    return result


def _declares_metrics(overlay: Mapping[str, Any]) -> bool:
    """``True`` se a missão redefine o conjunto de métricas do TOPSIS."""
    topsis = overlay.get("topsis")
    return isinstance(topsis, Mapping) and bool(topsis.get("metrics"))


def _deep_merge(base: Dict[str, Any], overlay: Mapping[str, Any]) -> Dict[str, Any]:
    """Mescla ``overlay`` sobre ``base`` recursivamente."""
    result = dict(base)
    for key, value in overlay.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, Mapping)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result
