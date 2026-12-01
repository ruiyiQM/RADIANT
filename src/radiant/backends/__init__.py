"""Local electronic-structure providers."""


def _reject_implicit_solvent(mean_field):
    if getattr(mean_field, "with_solvent", None) is not None:
        raise ValueError(
            "PySCF implicit-solvent mean fields (with_solvent, PCM, ddCOSMO) "
            "require a solvent response for forces, Fock propagation and NACs. "
            "Pass a gas-phase mean-field object."
        )
