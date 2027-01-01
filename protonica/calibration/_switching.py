"""
Test nonequilibrium switches and compare their efficiency.

The function :func:`crooksTest` tests a switch with Crooks' theorem. The function :func:`scanSwitch`
compares several switches, to find the most efficient one.
"""
import contextlib
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import openmm as mm
from openmm import unit as u

from .._quantities import inUnit
from ..integrator import NCMC_INTEGRATOR_INDEX, WATER_RESIDUE_NAMES
from ..moves import Proposal
from ..referenceenergies import waterModelOf
from ._box import _packedLoosely
from ._charging import _isHybrid
from ._estimators import _bar_point
from ._windows import fingerprintOf, writeWhole

if TYPE_CHECKING:  # only for type hints, because a runtime import would be circular
    from ..cphsimulation import CpHSimulation
    from ..ncmc import NCMCEngine

#: With fewer chains than this in one direction, their scatter alone is not a reliable error.
_ENOUGH_CHAINS = 4


class CrooksTest:
    """
    The work values of a switch between two protonation states in both directions, and their
    analysis.

    Crooks' theorem relates the work values of a switch that starts from equilibrium to those of the
    reverse switch. At every work ``W`` it says:

    ``RT ln(P_forward(W) / P_reverse(-W)) = W - deltaG``

    If the left side is plotted against ``W``, it has to be a line of slope 1. Another slope has one
    of two reasons. Either the switch is not time-reversible, and the populations of a run are then
    wrong, whatever its reference energies are. Or the switches of the test did not start from
    equilibrium, for example because the molecule had different conformations in the two directions.
    In this case the switch can be right, because the acceptance of a move does not need a start
    from equilibrium.

    A slope of 1 is necessary, but it is not sufficient. Each switch of the test is taken back, so
    the test does not show what a run does after it has accepted a switch.

    The function :func:`crooksTest` returns an object of this class. It can also be created from
    existing work values. For each direction, they are given as a list of arrays, with one array for
    each independent chain.

    Parameters
    ----------
    forward, reverse : sequence of array
        The work values in kJ/mol of the deprotonation and of the protonation, with one array for
        each chain. The work of the protonation has its own sign and is not reversed. A switch that
        became unstable has the value ``nan``.
    temperature : openmm.unit.Quantity or float
        The temperature. A bare number is in K.
    switchTime : openmm.unit.Quantity or float, optional
        The duration of one switch. A bare number is in ps.
    about : str, optional
        A description of the switch and the system. It is stored with the work values, and
        :meth:`load` combines files only if they have the same description.
    titrationInterval, timestep, numSites : optional
        The settings of a run that determine what happens between two switches. They are the number
        of steps between two sweeps, the length of a step (a bare number is in ps) and the number of
        titration sites that share these steps. They are used by :meth:`acceptedPerNanosecond`. The
        defaults are 500 steps of 2 fs and one site.

    Attributes
    ----------
    forward, reverse : list of numpy.ndarray
        The work values in kJ/mol, one array for each chain.
    temperature, switchTime : float
        The temperature in K and the duration of a switch in ps (``nan`` if it is not known).
    about : str
        The description of the switch and the system.
    titrationInterval, timestep, numSites : int, float, int
        The settings of a run between two switches (``timestep`` in ps).
    deltaG, deltaGSD : float
        The free energy of the deprotonation from BAR in kJ/mol, and its standard error. It is the
        free energy between these two states. It has to agree with the result of
        :func:`chargingFreeEnergyMBAR`, which comes from equilibrium sampling.
    slope, slopeSD : float
        The slope, which has to be 1, and its standard error. They come from a logistic regression
        of the direction on the work, which needs no bins. The value is ``nan`` if the work values
        of the two directions do not overlap, or if they would not overlap without one of the
        chains.
    dissipation : tuple of float
        The difference between the mean work and the free energy in kJ/mol, for the forward and the
        reverse direction.
    acceptance, acceptanceSD : float
        The fraction of the switches that are accepted at the pH at which both states are equally
        likely, and its standard error.
    numFailed : int
        The number of switches that became unstable and have no work value. They count as rejected.
        In a run, such a switch causes an error if its coordinates are lost.
    """

    def __init__(self, forward: Iterable[Any], reverse: Iterable[Any], temperature: Any, switchTime: Any = math.nan, about: str = "", *,
                 titrationInterval: int = 500, timestep: Any = 0.002, numSites: int = 1) -> None:
        self.forward, self.reverse = _chains(forward), _chains(reverse)
        self.numFailed = sum(int(np.sum(~np.isfinite(works))) for works in (*self.forward, *self.reverse))
        if not self.forward or not self.reverse:
            raise ValueError("Crooks' theorem needs the work values of both directions.")
        self.titrationInterval, self.timestep, self.numSites = int(titrationInterval), inUnit(timestep, "picosecond", "timestep"), int(numSites)
        self.temperature = inUnit(temperature, "kelvin", "temperature")
        self.switchTime, self.about = inUnit(switchTime, "picosecond", "switchTime"), str(about)
        self._RT = u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin) * self.temperature
        self.deltaG, self.slope, self.acceptance, *dissipation = self._found(self.forward, self.reverse)
        self.dissipation = tuple(dissipation)
        self.deltaGSD, self.slopeSD, self.acceptanceSD, *_ = self._errors()

    def _found(self, forward: Sequence[np.ndarray], reverse: Sequence[np.ndarray]) -> np.ndarray:
        """Return the free energy, the slope, the acceptance and the two dissipations of these work
        values."""
        there, back = _sound(forward), _sound(reverse)
        if not len(there) or not len(back):                          # every switch of one direction became unstable, so nothing is accepted
            return np.array([math.nan, math.nan, 0.0, math.nan, math.nan])
        deltaG = _bar_point(there / self._RT, back / self._RT) * self._RT
        accepted = 0.5 * (np.exp(-np.maximum(there - deltaG, 0.0) / self._RT).sum() / sum(map(len, forward))       # divided by the number of all switches, because an unstable one is rejected
                          + np.exp(-np.maximum(back + deltaG, 0.0) / self._RT).sum() / sum(map(len, reverse)))
        return np.array([deltaG, _slope(there / self._RT, -back / self._RT), accepted, there.mean() - deltaG, back.mean() + deltaG])

    def _errors(self) -> np.ndarray:
        """
        Calculate the standard errors with the jackknife over independent chains.

        If there are only a few chains, this error is a rough guess. The jackknife is then repeated
        with about ten pieces of the chains, and the larger of the two errors is used.

        The work values of one chain are not independent, because a rotamer can last longer than the
        chain.
        """
        errors = [np.full(5, math.nan)]
        if min(len(self.forward), len(self.reverse)) >= 2:
            errors.append(self._jackknife(self.forward, self.reverse))
        if min(len(self.forward), len(self.reverse)) < _ENOUGH_CHAINS:
            errors.append(self._jackknife(_pieces(self.forward), _pieces(self.reverse)))
        return np.fmax.reduce(errors)

    def _jackknife(self, *groups: List[np.ndarray]) -> np.ndarray:
        variance = np.zeros(5)
        for which, pieces in enumerate(groups):
            if len(pieces) < 2:
                return np.full(5, math.nan)
            left = []
            for k in range(len(pieces)):
                own = [*groups]
                own[which] = pieces[:k] + pieces[k + 1:]
                left.append(self._found(*own))
            variance += (len(pieces) - 1) / len(pieces) * np.sum((np.array(left) - np.mean(left, axis=0)) ** 2, axis=0)
        return np.sqrt(variance)

    @property
    def obeyed(self) -> Optional[bool]:
        """
        ``True`` if the slope is 1 within its error.

        The error is estimated from the scatter between the chains. If there are only a few of them,
        the error is itself uncertain, so the limit depends on their number. It is 3.3 standard
        errors with 16 chains in each direction, 3.6 with 8 and 4.9 with 4. If the switches start
        from equilibrium, a correct switch then fails in less than one test in 200. With fewer than
        four chains, the error comes from pieces of the chains, and the limit is three standard
        errors.

        The value is ``None`` if the work values of the two directions do not overlap enough to
        decide this. A correct switch can be too short for the test.
        """
        if math.isnan(self.slope) or math.isnan(self.slopeSD):
            return None
        chains = len(self.forward), len(self.reverse)
        limit = _allowedErrors(sum(chains) - 2) if min(chains) >= _ENOUGH_CHAINS else 3.0
        return bool(abs(self.slope - 1.0) <= limit * self.slopeSD)

    def acceptedPerNanosecond(self, titrationInterval: Optional[int] = None, timestep: Any = None, numSites: Optional[int] = None) -> float:
        """
        Return the number of accepted changes of state per nanosecond of computed dynamics.

        The number applies to the pH at which both states are equally likely. It measures the
        efficiency of a switch, because a longer switch is accepted more often but also costs more.
        A sweep makes one move for each site, and all sites share the dynamics between two sweeps.
        For a site with two forms, half of the moves propose the current form and run no switch.
        There are therefore ``2 * titrationInterval / numSites`` steps of dynamics for each switch.
        For histidine, which has three forms, only a third of the moves run no switch. This changes
        the number by a few percent.

        Parameters
        ----------
        titrationInterval : int, optional
            The number of steps between two sweeps, as for
            :class:`~protonica.cphsimulation.CpHSimulation`. The defaults of this argument and the
            next two are the values of the simulation that was tested. Give other values if the
            switch is meant for another simulation.
        timestep : openmm.unit.Quantity or float, optional
            The length of these steps. A bare number is in ps.
        numSites : int, optional
            The number of titration sites of the simulation.
        """
        steps, sites = self.titrationInterval if titrationInterval is None else titrationInterval, self.numSites if numSites is None else numSites
        between = 2.0 * steps * (self.timestep if timestep is None else inUnit(timestep, "picosecond", "timestep")) / sites
        return self.acceptance / (1e-3 * (self.switchTime + between))

    def printReport(self, file: Any = None) -> None:
        """Print a report of the results."""
        file, chains = file or sys.stdout, (len(self.forward), len(self.reverse))
        print(f"\n━━━ Crooks' theorem, {sum(map(len, self.forward))} forward and {sum(map(len, self.reverse))} "
              "reverse switches ━━━", file=file)
        verdict = (("the work values of the two directions hardly overlap, use a longer switch or more switches" if self.obeyed is None else
                      ("NOT 1, because the switch is not time-reversible or did not start from equilibrium" if not self.obeyed else
                         ("differs from 1 by more than its error, use more switches" if abs(self.slope - 1.0) > 2.0 * self.slopeSD else
                            ("1 within its error" if self.slopeSD <= 0.15 else
                               "1 within a large error, use more switches")))))
        slope = "--" if self.obeyed is None else f"{self.slope:.2f} ± {self.slopeSD:.2f}"
        if math.isfinite(self.deltaG):
            print(f"  slope               {slope:>15}   {verdict}", file=file)
            print(f"  free energy         {self.deltaG:8.2f} ± {self.deltaGSD:.2f} kJ/mol", file=file)
            print(f"  dissipated          {self.dissipation[0]:8.2f} forward, {self.dissipation[1]:.2f} reverse "
                  "(kJ/mol)", file=file)
        print(f"  accepted            {100.0 * self.acceptance:8.1f} ± {100.0 * self.acceptanceSD:.1f} % where both states are equally likely", file=file)
        if self.numFailed:
            print(f"  {self._failures()}. The time step is too long for these switches, or an atom without a "
                  "radius came too close to a charge.", file=file)
        if min(chains) < _ENOUGH_CHAINS:
            print(f"  The error comes from only {min(chains)} chain{'s' * (min(chains) > 1)} and can be too "
                  "small, because it does not include motions that are slower than a chain. Use at least eight chains.", file=file)

    def _failures(self) -> str:
        return (f"{self.numFailed} of {sum(map(len, (*self.forward, *self.reverse)))} switches became unstable, "
                "which counts as a rejection")

    def save(self, path: Union[str, os.PathLike]) -> None:
        """Write the work values to a file in NumPy's ``.npz`` format, which :meth:`load` can read."""
        works = {f"{name}_{k:03d}": chain for name, own in (("forward", self.forward), ("reverse", self.reverse)) for k, chain in enumerate(own)}
        settings = json.dumps({name: getattr(self, name) for name in ("temperature", "switchTime", "about", "titrationInterval", "timestep", "numSites")})
        writeWhole(os.fspath(path), lambda file: np.savez(file, settings=settings, **works), mode="wb")

    @classmethod
    def load(cls, paths: Union[str, os.PathLike, Iterable[Union[str, os.PathLike]]]) -> "CrooksTest":
        """
        Read the work values from one file, or combine those from several files.

        Several files can come from several jobs that have tested the same switch. Each job then
        counts as one chain, because its own chains followed one another. Each job can have its own
        box. However, all jobs have to sample the same conformations of the molecule. Otherwise the
        slope is smaller than 1, although the switch is right.

        Parameters
        ----------
        paths : str or path-like, glob pattern, or iterable of them
            The files that :meth:`save` has written.

        Raises
        ------
        ValueError
            If the files belong to different molecules, sites, states, engines or water models, or
            if their switches have different lengths or temperatures.
        """
        given = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
        files = [file for path in map(os.fspath, given) for file in ([path] if os.path.exists(path) else sorted(glob.glob(path)))]
        if not files:
            raise FileNotFoundError(f"There is no file {', '.join(map(str, given))}.")
        works: Dict[str, List[Any]] = {"forward": [], "reverse": []}
        settings: Dict[str, Any] = {}
        for path in files:
            with np.load(path) as file:
                own = json.loads(str(file["settings"]))
                settings = settings or own
                different = [name for name in ("about", "switchTime", "temperature") if repr(own[name]) != repr(settings[name])]
                if different:
                    raise ValueError(f"{path} belongs to a different test than the files before it: "
                                     + ", ".join(f"{name} is {own[name]} instead of {settings[name]}" for name in different)
                                     + ".")
                for direction, chains in works.items():
                    chains.append([file[name] for name in sorted(file.files) if name.startswith(direction)])
        works = {direction: jobs[0] if len(jobs) == 1 else [np.concatenate(job) for job in jobs] for direction, jobs in works.items()}
        return cls(works["forward"], works["reverse"], **settings)

    def plot(self, path: str, title: str = "", dpi: int = 150) -> bool:
        """
        Plot the work values of both directions, and compare the result with the line that the
        theorem requires.

        Returns
        -------
        bool
            ``False`` if no file was written, because matplotlib is not installed or because one
            direction has no valid work value. A warning is given in both cases.
        """
        if not math.isfinite(self.deltaG):
            warnings.warn(f"{self._failures()}, so there are no work values to plot.", UserWarning, stacklevel=2)
            return False
        try:
            import matplotlib                                        # noqa: F401
        except ImportError:
            warnings.warn("matplotlib is not installed, so the work values are not plotted (pip install "
                          "matplotlib).", UserWarning, stacklevel=2)
            return False
        self._figure(title).savefig(path, dpi=dpi, facecolor="white")
        return True

    def _figure(self, title: str) -> Any:
        from matplotlib.figure import Figure
        blue, orange, ink, gray, faint = "#257de0", "#d9730d", "#191919", "#666666", "#dcdcdc"
        there, back = _sound(self.forward), -_sound(self.reverse)
        figure = Figure(figsize=(7.4, 3.2), layout="constrained")
        figure.get_layout_engine().set(w_pad=0.1, h_pad=0.06)
        left, right = figure.subplots(1, 2)
        edges = np.histogram_bin_edges(np.concatenate([there, back]), bins=min(24, max(6, int(math.sqrt(len(there) + len(back))))))
        middles, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
        counts = [np.histogram(works, bins=edges)[0] for works in (there, back)]
        for works, count, color, name in zip((there, back), counts, (blue, orange), ("P$_\\mathrm{f}$(W)", "P$_\\mathrm{r}$(−W)")):
            left.stairs(count / (len(works) * width), edges, color=color, linewidth=1.6, fill=False, label=name)
            left.stairs(count / (len(works) * width), edges, color=color, alpha=0.14, fill=True)
        left.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=ink, handlelength=1.4, borderaxespad=0.2)
        left.axvline(self.deltaG, color=gray, linestyle=(0, (4, 2.5)), linewidth=1.1)
        left.set_title("Works", loc="left", fontsize=9, fontweight="bold", color=ink)
        left.set_title(f"ΔG {self.deltaG:.2f} ± {self.deltaGSD:.2f} kJ/mol".replace("-", "−"), loc="right", fontsize=8, color=gray)
        left.margins(y=0.14)
        lowest, highest = max(there.min(), back.min()), min(there.max(), back.max())         # the range of work values that occurs in both directions
        if highest > lowest:
            edges = np.linspace(lowest, highest, 9)
            middles, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
            counts = [np.histogram(works, bins=edges)[0] for works in (there, back)]
        both = (counts[0] > 0) & (counts[1] > 0)
        line = np.array([edges[0] - 9 * width, edges[-1] + 9 * width])
        right.plot(line, line - self.deltaG, color=gray, linestyle=(0, (4, 2.5)), linewidth=1.1)
        if both.any():
            forward, reverse = counts[0][both], counts[1][both]
            ratio = self._RT * np.log(forward / len(there) / (reverse / len(back)))
            right.errorbar(middles[both], ratio, yerr=self._RT * np.sqrt(1.0 / forward + 1.0 / reverse), linestyle="", marker="o", markersize=5.5,
                           markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.2, color=blue)
            right.set(xlim=(middles[both][0] - 1.5 * width, middles[both][-1] + 1.5 * width))
            span = middles[both][[0, -1]] - self.deltaG
            right.set_ylim(min(span[0], (ratio - 2 * self._RT).min()) - width, max(span[1], (ratio + 2 * self._RT).max()) + width)
        right.set_title("Crooks' theorem", loc="left", fontsize=9, fontweight="bold", color=ink)
        right.set_title("too little overlap for a slope" if self.obeyed is None else f"slope {self.slope:.2f} ± {self.slopeSD:.2f}", loc="right", fontsize=8, color=gray)
        start = max(right.get_xlim()[0], right.get_ylim()[0] + self.deltaG)                  # the label of the line is placed where the line enters the panel
        right.annotate("slope 1", (start, start - self.deltaG), xytext=(26, 2), textcoords="offset points", fontsize=8, color=gray)
        for panel, name in ((left, "density (mol/kJ)"), (right, "RT ln[P$_\\mathrm{f}$(W) / P$_\\mathrm{r}$(−W)] (kJ/mol)")):
            panel.set_xlabel("work W (kJ/mol)", fontsize=8, color=ink)
            panel.set_ylabel(name, fontsize=8, color=ink)
            panel.grid(color=faint, linewidth=0.8)
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
            panel.spines[["left", "bottom"]].set_color(gray)
            panel.tick_params(labelsize=8, length=3, color=gray, labelcolor=ink)
        if title:
            figure.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=ink)
        return figure


def crooksTest(simulation: "CpHSimulation", protonatedState: int, deprotonatedState: int, *, siteIndex: int = 0, chains: int = 16,
               numSamples: int = 12, sampleInterval: int = 5000, equilibrationSteps: int = 50_000,
               progress: Optional[Callable[[int, int], None]] = None) -> CrooksTest:
    """
    Test the switch of a simulation by running it between two protonation states in both directions.

    The acceptance criterion needs a switch that is time-reversible. If the switches also start from
    equilibrium, their work values obey Crooks' theorem (:class:`CrooksTest`). The slope is then 1,
    and the free energy is the one that :func:`chargingFreeEnergyMBAR` gives for the same two
    states. Use this test for a new switch or a new force field. The test makes no moves, so the pH
    and the reference energies do not matter.

    Each chain starts with new velocities and runs ``equilibrationSteps`` in the state in which the
    switch starts. After that, it runs one switch after every ``sampleInterval`` steps. The chains
    follow one another, alternately forward and reverse, so each of them starts from a conformation
    of the other state. If the molecule changes its conformation more slowly than the equilibration
    takes, the slope can differ from 1 although the switch is right. Use a model compound for this
    reason, and hold its backbone and its side chain with a restraint. The guide shows this for a
    cysteine. With the default settings and a switch of 40 ps, the test takes 22 ns of dynamics.
    This is 20 minutes on a recent GPU for a model compound.

    At the end, the simulation is restored to its previous state. A second call therefore starts
    from the same configuration and with the same velocities, so its results are not independent of
    those of the first call. To get more switches, use more ``chains``, or run some dynamics before
    the next call.

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation, which needs an NCMC engine and relaxed positions. The other sites stay in
        their current states.
    protonatedState, deprotonatedState : int
        The two states of the site, as for :func:`chargingFreeEnergyMBAR`. The function
        :func:`channelEdges` returns the states of a channel.
    siteIndex : int, default=0
        The index of the titration site.
    chains : int, default=16
        The number of chains in each direction. The error is calculated from the scatter between
        them.
    numSamples : int, default=12
        The number of switches in each chain. With the default settings, the error of the slope is
        about 0.1. Four times as many switches halve it.
    sampleInterval : int, default=5000
        The number of steps of dynamics before each switch.
    equilibrationSteps : int, default=50000
        The number of steps of dynamics at the start of each chain. After these steps, the solvent
        and everything else that follows the charge has to be in equilibrium with the state. If a
        longer equilibration brings a wrong slope back to 1, the switch is right, and the
        equilibration was too short.
    progress : callable, optional
        A function that is called as ``progress(done, total)`` after each switch, for example
        ``lambda done, total: print(done, "of", total, flush=True)``.

    Returns
    -------
    CrooksTest
        The work values, the slope, the free energy and the cost of a move. A switch that becomes
        unstable is counted, and the test continues.

    Raises
    ------
    TypeError
        If the simulation has the hybrid engine, because its moves are not switches.

    Warns
    -----
    UserWarning
        If the volume of the box stays different from the one at 1 bar, as in a box that
        ``addSolvent`` has just packed. The free energy then belongs to this box.
    """
    _warnOfLooseBox(simulation)
    works, = _sampledWorks([simulation], protonatedState, deprotonatedState, siteIndex, chains, numSamples, sampleInterval, equilibrationSteps, progress)
    return works


def scanSwitch(makeSimulation: Callable[["NCMCEngine"], "CpHSimulation"], engines: Mapping[str, "NCMCEngine"], protonatedState: int,
               deprotonatedState: int, *, siteIndex: int = 0, chains: int = 16, numSamples: int = 12, sampleInterval: int = 5000,
               equilibrationSteps: int = 50_000, titrationInterval: Optional[int] = None, numSites: Optional[int] = None,
               progress: Optional[Callable[[int, int], None]] = None, verbose: bool = True) -> Dict[str, CrooksTest]:
    """
    Compare switches of different length or type, to choose the most efficient one.

    Every engine runs its switch from the same configurations, which are sampled with the first
    simulation. The results therefore differ only because of the switch. A longer switch dissipates
    less work and is accepted more often, but it also costs more. The number to compare is
    :meth:`CrooksTest.acceptedPerNanosecond`. The following example compares four lengths::

        engines = {f"{0.8 * steps:g} ps": NCMCEngine(propagationSteps=steps)
                   for steps in (12, 24, 50, 100)}

        def make(engine):
            return buildSolvatedModelCompound(
                PDBFile("ACE-CYS-NME.pdb"), CpHForceField("amber10-constph.xml", "tip3p.xml"),
                pressure=1.0*bar, equilibrationSteps=50000, engine=engine)

        scan = scanSwitch(make, engines, 0, 1)

    Parameters
    ----------
    makeSimulation : callable
        A function that creates the simulation for an engine. The system has to be the same each
        time, and the positions must be set. Each simulation needs a separate ``System``, integrator
        and list of sites (``modeller.getTitrationSites()`` returns new sites at each call).
    engines : dict
        The engines. The keys are the names that they have in the table.
    protonatedState, deprotonatedState, siteIndex, chains, numSamples, sampleInterval, equilibrationSteps, progress
        As for :func:`crooksTest`.
    titrationInterval, numSites : int, optional
        The number of steps between two sweeps and the number of titration sites in the runs for
        which the engine is meant. They are only needed if they differ from those of the simulations
        (:meth:`CrooksTest.acceptedPerNanosecond`).
    verbose : bool, default=True
        Print the table at the end, and the progress after every tenth of the scan.

    Returns
    -------
    dict
        The results, as ``{name: CrooksTest}``.
    """
    simulations, began = [makeSimulation(engine) for engine in engines.values()], time.monotonic()
    _warnOfLooseBox(simulations[0])

    def told(done: int, total: int) -> None:
        if progress is not None:
            progress(done, total)
        if verbose and done * 10 // total > (done - 1) * 10 // total:
            left = (time.monotonic() - began) * (total - done) / done
            print(f"[{time.strftime('%H:%M')}] {done} of {total} configurations" + (f", {left / 60.0:.0f} min to go" if left > 60.0 else ""), flush=True)
    found = dict(zip(engines, _sampledWorks(simulations, protonatedState, deprotonatedState, siteIndex, chains, numSamples, sampleInterval,
                                            equilibrationSteps, told)))
    if verbose:
        width = max(8, *(len(str(name)) for name in found))
        print(f"\n  {'switch':<{width}}{'length':>10}{'dissipated (kJ/mol)':>22}{'accepted':>14}{'per ns':>8}{'slope':>15}")
        for name, one in found.items():
            slope = "--" if one.obeyed is None else f"{one.slope:.2f} ± {one.slopeSD:.2f}"
            dissipated = f"{one.dissipation[0]:>13.2f}, {one.dissipation[1]:>6.2f}" if math.isfinite(one.deltaG) else f"{'--':>21}"
            print(f"  {str(name):<{width}}{one.switchTime:>7.4g} ps{dissipated}{100.0 * one.acceptance:>8.0f}"
                  f" ± {100.0 * one.acceptanceSD:.0f} %{one.acceptedPerNanosecond(titrationInterval, numSites=numSites):>8.1f}{slope:>15}")
        for name, one in found.items():
            if one.numFailed:
                print(f"  {name}: {one._failures()}.")
    return found


def _warnOfLooseBox(simulation: "CpHSimulation") -> None:
    loose = _packedLoosely(simulation)
    if loose:
        warnings.warn(f"The box of this simulation has not relaxed: {loose}. The free energy will belong to this "
                      "density. For a cysteine in a box directly after addSolvent, the error is 4.6 kJ/mol. "
                      "Relax the box with a barostat (pressure= and equilibrationSteps= of "
                      "buildSolvatedModelCompound).",
                      UserWarning, stacklevel=3)


def _sampledWorks(simulations: Sequence["CpHSimulation"], protonatedState: int, deprotonatedState: int, siteIndex: int, chains: int, numSamples: int,
                  sampleInterval: int, equilibrationSteps: int, progress: Optional[Callable[[int, int], None]]) -> List[CrooksTest]:
    """Run the switch of each simulation from configurations that the first simulation samples, and
    return the work values."""
    first = simulations[0]
    if any(_isHybrid(simulation) for simulation in simulations):
        raise TypeError("The moves of the hybrid engine are not switches. Their work is the difference in the GB "
                        "energy of one configuration between two states.")
    if len({fingerprintOf(simulation) for simulation in simulations}) > 1:
        raise ValueError("makeSimulation must return a simulation of the same system for each engine, because "
                         "all engines start from the same configurations.")
    generator = random.Random(f"{first.seed} crooks {first.currentStep}")
    works: List[Dict[int, List[List[float]]]] = [{protonatedState: [], deprotonatedState: []} for _ in simulations]
    done, total = 0, 2 * chains * numSamples
    with contextlib.ExitStack() as after:
        for simulation in simulations:
            after.enter_context(_putBack(simulation))
            simulation._followIntegrator()                           # as before every sweep, because the step size may have changed since the simulation was created
        states = [site.currentState for site in first.titrationSites]
        for _ in range(chains):
            for start, end in ((protonatedState, deprotonatedState), (deprotonatedState, protonatedState)):
                states[siteIndex] = start
                proposal = Proposal(sites=[siteIndex], oldStates=[start], newStates=[end])
                for simulation, own in zip(simulations, works):
                    simulation.setProtonationStates(states)
                    own[start].append([])
                first.context.setVelocitiesToTemperature(first.temperature, generator.randrange(1, 2**31))
                first.step(equilibrationSteps)
                for _ in range(numSamples):
                    first.step(sampleInterval)
                    now = first.context.getState(getPositions=True, getVelocities=True)
                    for simulation, own in zip(simulations, works):
                        if simulation is not first:                  # the box comes first, because the positions belong to it
                            simulation.context.setPeriodicBoxVectors(*now.getPeriodicBoxVectors())
                            simulation.context.setPositions(now.getPositions(asNumpy=True))
                            simulation.context.setVelocities(now.getVelocities(asNumpy=True))
                        move = simulation.titration.ncmcMove
                        try:
                            work, before = move.run(proposal)
                        except mm.OpenMMException as error:          # the move has already restored the simulation
                            if "NaN" not in str(error):
                                raise
                            work = math.nan * u.kilojoule_per_mole
                        else:
                            move.reject(before)
                        simulation.setProtonationStates(states)
                        own[start][-1].append(work.value_in_unit(u.kilojoule_per_mole))
                    done += 1
                    if progress is not None:
                        progress(done, total)
    found = []
    for simulation, own in zip(simulations, works):
        driver, propagator = simulation.titration.ncmcMove.driver, simulation.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX)
        steps = driver.numSegments * driver.propagationKernel.stepsPerSegment
        found.append(CrooksTest(own[protonatedState], own[deprotonatedState], first.temperature, steps * propagator.getStepSize(),
                                _aboutSwitch(simulation, siteIndex, protonatedState, deprotonatedState), titrationInterval=simulation.titrationInterval,
                                timestep=simulation.integrator.getStepSize(), numSites=len(simulation.titrationSites)))
    return found


def _aboutSwitch(simulation: "CpHSimulation", siteIndex: int, protonatedState: int, deprotonatedState: int) -> str:
    """
    Return a description of the switch and the system to which the work values belong.

    It names the site and its two states, the states of the other sites, the engine and the water,
    and it says whether there are ions. It also contains a number that is calculated from the
    molecules in the box and the parameters of the two states.

    The number of water molecules and ions is not part of the description. It differs between jobs
    that start from different structures of one molecule, and these jobs should have the same
    description.
    """
    site, residues = simulation.titrationSites[siteIndex], [] if simulation.topology is None else list(simulation.topology.residues())
    others = [str(other.currentState) for k, other in enumerate(simulation.titrationSites) if k != siteIndex]
    solutes = [residue for residue in residues if residue.name not in WATER_RESIDUE_NAMES]
    molecules = [residue.name for residue in solutes if len(list(residue.atoms())) > 1]
    water, words = waterModelOf(simulation.topology, simulation.system) if len(solutes) < len(residues) else ("no water", "")
    parameters = [(atom.name, repr(atom.nonbondedParams)) for state in (protonatedState, deprotonatedState) for atom in site.protonationStates[state].atoms]
    number = hashlib.sha256(repr((molecules, parameters, None if water else words)).encode("utf-8")).hexdigest()[:12]
    return (f"{site.referenceKey} (residue {site.residueIndex}), state {protonatedState} to {deprotonatedState}"
            + (f" with other sites in state {', '.join(others)}" if others else "")
            + f", {simulation.engine!r}, in {water or 'a custom water model'}"
            + (" with ions" if len(molecules) < len(solutes) else "") + f", molecules {number}")


@contextlib.contextmanager
def _putBack(simulation: "CpHSimulation") -> Iterator[None]:
    """Restore the positions, the clock and the states of a simulation at the end of a ``with``
    block. Its reporters are not called in the meantime."""
    before = simulation.context.getState(getPositions=True, getVelocities=True, getParameters=False)
    states, reporters = [site.currentState for site in simulation.titrationSites], list(simulation.reporters)
    simulation.reporters.clear()
    try:
        yield
    finally:
        simulation.reporters.extend(reporters)
        simulation.setProtonationStates(states)
        simulation.context.setState(before)                          # this also restores the time and the step count


def _chains(works: Iterable[Any]) -> List[np.ndarray]:
    """Return the work values of one direction, with one array for each chain. A plain list of
    numbers counts as one chain."""
    works = list(works)
    return [np.asarray(own, dtype=float) for own in ([works] if works and np.ndim(works[0]) == 0 else works) if len(own)]


def _sound(chains: Sequence[np.ndarray]) -> np.ndarray:
    """Return the work values of all chains together, without those that are not finite."""
    works = np.concatenate(chains) if chains else np.zeros(0)
    return works[np.isfinite(works)]


def _allowedErrors(degreesOfFreedom: float) -> float:
    """
    Return how many standard errors a result may be away from the right value.

    If a standard error is known exactly, 99.7 % of all right results are within three of them. An
    error that was estimated from a few numbers is itself uncertain and often too small. A limit of
    three errors then rejects too many right results. This function returns the limit that includes
    99.7 % of them again. It is a quantile of Student's t distribution. The limit is 4.9 for 6
    degrees of freedom and 3.6 for 14, and it approaches 3 for many.

    The quantile is calculated with the expansion of Fisher and Cornish (Technometrics 1960, 2,
    209), so that SciPy is not needed. The expansion is valid from three degrees of freedom on.
    """
    nu = float(degreesOfFreedom)
    return 3.0 + 7.5 / nu + 17.25 / nu**2 + 30.1875 / nu**3 + 38.6016 / nu**4


def _pieces(chains: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Divide the chains of one direction into about ten pieces."""
    each = max(2, math.ceil(10 / len(chains)))
    return [piece for works in chains for piece in np.array_split(works, min(each, len(works)))]


def _slope(there: np.ndarray, back: np.ndarray) -> float:
    """
    Calculate the slope of ``ln(P_forward(W) / P_reverse(-W))`` against ``W`` (both in RT) by
    logistic regression.

    ``back`` contains the work values of the reverse switch with the opposite sign. The fraction of
    the values at one ``W`` that come from the forward switches is a logistic function of ``W``, and
    the slope of this function is the result. The method is that of Shirts et al., Phys. Rev. Lett.
    2003, 91, 140601, where the slope is assumed to be 1.
    """
    if there.min() >= back.max() or there.max() <= back.min():
        return math.nan                                              # without an overlap, the slope can be arbitrarily steep
    works, forward = np.concatenate([there, back]), np.concatenate([np.ones(len(there)), np.zeros(len(back))])
    middle, width = works.mean(), works.std() or 1.0
    x = np.stack([np.ones(len(works)), (works - middle) / width])
    fit = np.zeros(2)
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(fit @ x, -700.0, 700.0)))
        spread = x * (p * (1.0 - p))
        curvature = spread @ x.T
        if not np.linalg.cond(curvature) < 1e12:
            return math.nan
        step = np.linalg.solve(curvature, x @ (forward - p))
        fit += step * min(1.0, 5.0 / max(5.0, np.abs(step).max()))
        if np.abs(step).max() < 1e-9:
            return float(fit[1] / width)
    return math.nan
