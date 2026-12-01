"""Real-time adiabatic states for nonadiabatic trajectories."""

from importlib import import_module

__version__ = "0.0.1"

_EXPORTS = {
    "CNOptions": ".core.propagation",
    "LocalExecution": ".core.execution",
    "MASH": ".methods.mash",
    "NuclearState": ".core.state",
    "OrbitalState": ".core.state",
    "PaperFD": ".core.coupling",
    "PySCFProvider": ".backends.pyscf",
    "Trajectory": ".driver",
    "ZVectorNAC": ".backends.pyscf_nac",
    "cayley_frequency": ".numerics",
    "follow_path": ".driver",
    "inverse_cayley_frequency": ".numerics",
    "load_checkpoint": ".restart",
    "save_checkpoint": ".restart",
    "select_hop_axis": ".core.coupling",
}
__all__ = [*_EXPORTS, "__version__"]


def __getattr__(name):
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())
