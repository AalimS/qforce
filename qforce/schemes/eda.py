import os
import numpy as np
from .creator import CustomStructureCreator, MultipleStructureCalculationIterCreator, CalculationStorage

class EdaCreator(CustomStructureCreator):
    """
    Single-structure dimer EDA.
    Provide:
      - coords: (N,3) Å
      - atnums: (N,) Z
      - fragments: list of 1D index arrays [fragA_idx, fragB_idx]
    """
    def __init__(self, coords, atnums, fragments, weight=0, rem_overrides=None):
        super().__init__(weight)
        self.init_coords = np.asarray(coords, float)
        self.atnums = np.asarray(atnums, int)
        self.fragments = [np.asarray(f, int) for f in fragments]
        self.rem_overrides = rem_overrides or {}

        self._eda = CalculationStorage()

    # Q-Force convention accessors
    def enouts(self, select='all'):  # no generic energies
        return []
    def gradouts(self, select='all'):
        return []
    def hessouts(self, select='all'):
        return []

    # EDA results accessor
    def edaouts(self):
        return self._eda.results

    def setup_main(self, qm):
        folder = qm.pathways.getdir("eda", create=True)
        calc = qm.setup_eda_calculation(
            folder=folder,
            coords=self.init_coords,
            atnums=self.atnums,
            fragments=self.fragments,
            rem_overrides=self.rem_overrides
        )
        self._eda.calculations.append(calc)

    def check_main(self):
        return self._check(self._eda.calculations)

    def parse_main(self, qm):
        results = []
        for calculation in self._eda.calculations:
            files = calculation.check()  # returns dict/path bundle
            eda_res = qm.read_eda(files)  # dict with components
            results.append(eda_res)
        self._eda.results = results


class EdaCalculationIterCreator(MultipleStructureCalculationIterCreator):
    """
    Multi-structure (e.g., from conformers). Provide an iterator that yields
    (coords, atnums, fragments) tuples.
    """
    def __init__(self, structure_iter, rem_overrides=None, weight=0):
        super().__init__(weight)
        self._structure_iter = structure_iter
        self.rem_overrides = rem_overrides or {}

    def _structure_iter(self):
        raise NotImplementedError  # user supplies at __init__ time

    def setup_main(self, qm):
        folder = self.folder or qm.pathways.getdir("eda", create=True)
        os.makedirs(folder, exist_ok=True)
        self._calcs.calculations = []
        for coords, atnums, fragments in self._structure_iter():
            self._calcs.calculations.append(
                qm.setup_eda_calculation(
                    folder=folder,
                    coords=coords,
                    atnums=atnums,
                    fragments=fragments,
                    rem_overrides=self.rem_overrides
                )
            )

    def parse_main(self, qm):
        results = []
        for calculation in self._calcs.calculations:
            files = calculation.check()
            results.append(qm.read_eda(files))
        self._calcs.results = results

    def enouts(self): return []
    def gradouts(self): return []
    def hessouts(self): return []

