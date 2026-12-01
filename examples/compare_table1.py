"""Compare trans-diimide NAC directions at the recomputed Table 1 geometry."""

import argparse
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from radiant import CNOptions, LocalExecution, OrbitalState, PaperFD, PySCFProvider, ZVectorNAC


TABLE1 = Path(__file__).resolve().parent / "data" / "table1_recomputed.npz"
TABLE1_INTERVALS = (.05, .10, .40, .50, 1., 2., 4.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dt", type=float, nargs="+", help="signed probe intervals in atomic units")
    args = parser.parse_args()
    with np.load(TABLE1, allow_pickle=False) as fixture:
        mol = gto.M(atom=list(zip(("N", "N", "H", "H"), fixture["positions_bohr"])),
                    basis="6-31g*", unit="Bohr", verbose=0)
        mf = scf.RHF(mol)
        mf.chkfile = None
        mf.max_memory = 1000
        mf.kernel()
        np.testing.assert_allclose(mf.get_ovlp(), fixture["overlap"], atol=1e-12, rtol=0)
        states = tuple(OrbitalState((fixture[name + "_coeff"],), (fixture[name + "_occ"],))
                       for name in ("ground", "excited"))
        execution = LocalExecution([PySCFProvider(mf, density_convention="paper_real") for _ in states], states)
        analytic = ZVectorNAC().compute(execution).real_direction
        static = fixture["static_direction"]
    intervals = TABLE1_INTERVALS if args.dt is None else args.dt
    print(f"Absolute cosine of analytic NAC and static FD: {abs(np.sum(analytic * static)):.9f}")
    print("dt (a.u.)   Raw FD vs analytic   Drift-corrected FD vs analytic   Raw FD vs static FD")
    options = CNOptions(tolerance=1e-6, max_iterations=40)
    for dt in intervals:
        raw = PaperFD(dt=dt, options=options, subtract_drift=False).compute(execution).real_direction
        corrected = PaperFD(dt=dt, options=options).compute(execution).real_direction
        print(f"{dt:9.3f}   {abs(np.sum(raw * analytic)):18.9f}"
              f"   {abs(np.sum(corrected * analytic)):30.9f}   {abs(np.sum(raw * static)):19.9f}")


if __name__ == "__main__":
    main()
