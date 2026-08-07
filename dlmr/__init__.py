from .model import DLMRConfig, DLMRModel

__all__ = [
    "DLMRConfig",
    "DLMRModel",
    "DLMRRunner",
]


def __getattr__(name: str):
    if name == "DLMRRunner":
        from .runner import DLMRRunner

        return DLMRRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
