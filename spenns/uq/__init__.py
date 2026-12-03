from __future__ import annotations

from enum import StrEnum


class UQMethod(StrEnum):
    EPINET = "epinet"
    DEEP_ENSEMBLE = "deep_ensemble"
    MC_DROPOUT = "mc_dropout"


UQ_METHOD_EPINET = UQMethod.EPINET
UQ_METHOD_DEEP_ENSEMBLE = UQMethod.DEEP_ENSEMBLE
UQ_METHOD_MC_DROPOUT = UQMethod.MC_DROPOUT
SUPPORTED_UQ_METHODS = (
    UQ_METHOD_EPINET,
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_MC_DROPOUT,
)


def normalize_token(value: str) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def normalize_uq_method(uq_method: str | UQMethod) -> UQMethod:
    method_norm = normalize_token(str(uq_method))
    aliases = {
        "spenn": UQMethod.EPINET,
        "spenns": UQMethod.EPINET,
        "s_penn": UQMethod.EPINET,
        "s_penns": UQMethod.EPINET,
        "ensemble": UQMethod.DEEP_ENSEMBLE,
        "deepensemble": UQMethod.DEEP_ENSEMBLE,
        "mcdropout": UQMethod.MC_DROPOUT,
    }
    method = aliases.get(method_norm, method_norm)
    try:
        return UQMethod(method)
    except ValueError as exc:
        supported = ", ".join(SUPPORTED_UQ_METHODS)
        raise ValueError(f"Unknown uq method {uq_method!r}. Supported: {supported}.") from exc


__all__ = ["UQMethod"]
