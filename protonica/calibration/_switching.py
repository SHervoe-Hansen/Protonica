"""
Whether a nonequilibrium switch is what the acceptance criterion takes it for, and which one is worth its time:
:func:`crooksTest` and :func:`scanSwitch`.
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

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation
    from ..ncmc import NCMCEngine

#: With fewer chains than this in a direction their scatter alone is no error.
_ENOUGH_CHAINS = 4


class CrooksTest:
    """
    The works of a switch between two protonation states in both directions, and what they say.

    By Crooks' theorem the works of a switch that starts from equilibrium, and those of the switch back, are related at every work ``W``:

    ``RT ln(P_forward(W) / P_reverse(-W)) = W - deltaG``

    The acceptance criterion rests on that. So the left side, drawn against ``W``, has to be a line of slope 1. Another slope means that a switch does
    not start from equilibrium, or is not reversible, and then the populations of a run are wrong, whatever its reference energies are.

    A slope of 1 is necessary and not sufficient. Each switch is taken back, so the test says nothing of what a run does with one that it
    accepts.

    Made by :func:`crooksTest`, or from works that are there: a list of arrays for each direction, one for each independent chain.

    Parameters
    ----------
    forward, reverse : sequence of array
        The works in kJ/mol of the deprotonation, and of the protonation in its own sign, one array for each chain. That of a switch which
        came apart is no number (``nan``).
    temperature : openmm.unit.Quantity or float
        The temperature; a bare number is in K.
    switchTime : openmm.unit.Quantity or float, optional
        How long one switch takes; a bare number is in ps.
    about : str, optional
        What the works are of. It is kept with them, and :meth:`load` puts works together only if it is the same.
    titrationInterval, timestep, numSites : optional
        What a run does between two switches, for :meth:`acceptedPerNanosecond`: the steps between two sweeps, their length (a bare number is in
        ps), and the titration sites that share them. The defaults are 500 steps of 2 fs and one site.

    Attributes
    ----------
    forward, reverse : list of numpy.ndarray
        The works in kJ/mol, one array for each chain.
    temperature, switchTime : float
        In K and ps (``nan`` if it is not known).
    about : str
        What the works are of.
    titrationInterval, timestep, numSites : int, float, int
        What a run does between two switches (``timestep`` in ps).
    deltaG, deltaGSD : float
        The free energy of the deprotonation by BAR, in kJ/mol, and its standard error. It is that of these two states, as
        :func:`chargingFreeEnergyMBAR` gives it from equilibrium sampling, and the two have to agree.
    slope, slopeSD : float
        The slope, which has to be 1, and its standard error: from a logistic regression of the direction on the work, which needs no
        bins. ``nan`` if the works of the two directions do not overlap, or would not without one of the chains.
    dissipation : tuple of float
        By how much the mean work exceeds the free energy, in kJ/mol, forward and reverse.
    acceptance, acceptanceSD : float
        The part of the switches that are accepted at the pH where both states are equally likely.
    numFailed : int
        How many switches came apart, so that their work is no number. They count as refused. (A run ends with an error at one whose coordinates are lost.)
    """

    def __init__(self, forward: Iterable[Any], reverse: Iterable[Any], temperature: Any, switchTime: Any = math.nan, about: str = "", *,
                 titrationInterval: int = 500, timestep: Any = 0.002, numSites: int = 1) -> None:
        self.forward, self.reverse = _chains(forward), _chains(reverse)
        self.numFailed = sum(int(np.sum(~np.isfinite(works))) for works in (*self.forward, *self.reverse))
        if not self.forward or not self.reverse:
            raise ValueError("The theorem is about the works of both directions.")
        self.titrationInterval, self.timestep, self.numSites = int(titrationInterval), inUnit(timestep, "picosecond", "timestep"), int(numSites)
        self.temperature = inUnit(temperature, "kelvin", "temperature")
        self.switchTime, self.about = inUnit(switchTime, "picosecond", "switchTime"), str(about)
        self._RT = u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin) * self.temperature
        self.deltaG, self.slope, self.acceptance, *dissipation = self._found(self.forward, self.reverse)
        self.dissipation = tuple(dissipation)
        self.deltaGSD, self.slopeSD, self.acceptanceSD, *_ = self._errors()

    def _found(self, forward: Sequence[np.ndarray], reverse: Sequence[np.ndarray]) -> np.ndarray:
        """The free energy, the slope, the acceptance and the dissipations of these works."""
        there, back = _sound(forward), _sound(reverse)
        if not len(there) or not len(back):                          # (all of one direction came apart, and nothing is accepted)
            return np.array([math.nan, math.nan, 0.0, math.nan, math.nan])
        deltaG = _bar_point(there / self._RT, back / self._RT) * self._RT
        accepted = 0.5 * (np.exp(-np.maximum(there - deltaG, 0.0) / self._RT).sum() / sum(map(len, forward))       # (of all: one that came apart is refused)
                          + np.exp(-np.maximum(back + deltaG, 0.0) / self._RT).sum() / sum(map(len, reverse)))
        return np.array([deltaG, _slope(there / self._RT, -back / self._RT), accepted, there.mean() - deltaG, back.mean() + deltaG])

    def _errors(self) -> np.ndarray:
        """
        Standard errors by the jackknife over independent chains. If these are few, that error is a guess, and the larger is taken of it and of the
        one over some ten pieces of the chains.

        Works of one chain are not independent: its water and its rotamers move on in nanoseconds.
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
        Whether the slope is 1 within three standard errors. ``None`` if the works of the two directions overlap too little to tell: a switch that is
        right can be too short for the test.
        """
        return None if math.isnan(self.slope) or math.isnan(self.slopeSD) else bool(abs(self.slope - 1.0) <= 3.0 * self.slopeSD)

    def acceptedPerNanosecond(self, titrationInterval: Optional[int] = None, timestep: Any = None, numSites: Optional[int] = None) -> float:
        """
        How many changes of state are accepted in a nanosecond of computed dynamics, at the pH where both states are equally likely.

        That is what a switch is worth: a longer one is accepted more often, and costs more. A sweep gives each site one move, half of the
        moves of a site with two forms propose to stay as it is and run no switch, and all sites share the dynamics between two sweeps. So a switch
        goes with ``2 * titrationInterval / numSites`` steps of dynamics. (Of a histidine's moves, which has three forms, it is a third. That makes some percent.)

        Parameters
        ----------
        titrationInterval : int, optional
            The steps between two sweeps, as :class:`~protonica.cphsimulation.CpHSimulation` takes it. This and the next two are those of the simulation that was
            tested, unless the switch is for another one.
        timestep : openmm.unit.Quantity or float, optional
            The length of these steps; a bare number is in ps.
        numSites : int, optional
            The titration sites of the simulation.
        """
        steps, sites = self.titrationInterval if titrationInterval is None else titrationInterval, self.numSites if numSites is None else numSites
        between = 2.0 * steps * (self.timestep if timestep is None else inUnit(timestep, "picosecond", "timestep")) / sites
        return self.acceptance / (1e-3 * (self.switchTime + between))

    def printReport(self, file: Any = None) -> None:
        """Print what the works say."""
        file, chains = file or sys.stdout, (len(self.forward), len(self.reverse))
        print(f"\n━━━ Crooks' theorem, {sum(map(len, self.forward))} switches forward and {sum(map(len, self.reverse))} back ━━━", file=file)
        verdict = ("the works of the two directions hardly overlap: take a longer switch, or more of them" if self.obeyed is None else
                   "NOT 1: the switch does not start from equilibrium, or is not reversible" if not self.obeyed else
                   "off 1 by more than its error: take more switches" if abs(self.slope - 1.0) > 2.0 * self.slopeSD else
                   "1, as it has to be" if self.slopeSD <= 0.15 else "1 within an error that says little: take more switches")
        slope = "--" if self.obeyed is None else f"{self.slope:.2f} ± {self.slopeSD:.2f}"
        if math.isfinite(self.deltaG):
            print(f"  slope               {slope:>15}   {verdict}", file=file)
            print(f"  free energy         {self.deltaG:8.2f} ± {self.deltaGSD:.2f} kJ/mol", file=file)
            print(f"  dissipated          {self.dissipation[0]:8.2f} forward, {self.dissipation[1]:.2f} back (kJ/mol)", file=file)
        print(f"  accepted            {100.0 * self.acceptance:8.1f} ± {100.0 * self.acceptanceSD:.1f} % where both states are equally likely", file=file)
        if self.numFailed:
            print(f"  {self._failures()}: the step is too long for them, or an atom without a radius met a charge.", file=file)
        if min(chains) < _ENOUGH_CHAINS:
            print(f"  The error is that of {min(chains)} chain{'s' * (min(chains) > 1)} and can be too small: it does not know of motions that take longer than a "
                  f"chain. Take eight.", file=file)

    def _failures(self) -> str:
        return f"{self.numFailed} of {sum(map(len, (*self.forward, *self.reverse)))} switches came apart and count as refused"

    def save(self, path: Union[str, os.PathLike]) -> None:
        """Write the works to a file (NumPy's ``.npz``), from which :meth:`load` reads them."""
        works = {f"{name}_{k:03d}": chain for name, own in (("forward", self.forward), ("reverse", self.reverse)) for k, chain in enumerate(own)}
        settings = json.dumps({name: getattr(self, name) for name in ("temperature", "switchTime", "about", "titrationInterval", "timestep", "numSites")})
        writeWhole(os.fspath(path), lambda file: np.savez(file, settings=settings, **works), mode="wb")

    @classmethod
    def load(cls, paths: Union[str, os.PathLike, Iterable[Union[str, os.PathLike]]]) -> "CrooksTest":
        """
        The works of one file, or of several together: the tests that several jobs have made of the same switch. Each job is one chain then, because its
        own chains have followed one another. The jobs can begin from different structures of one molecule, each in a box of its own.

        Parameters
        ----------
        paths : str or path-like, glob pattern, or iterable of them
            The files that :meth:`save` wrote.

        Raises
        ------
        ValueError
            If the files are of different molecules, sites, states, engines or waters, or of switches of another length or temperature.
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
                    raise ValueError(f"{path} is about something else than the files before it: "
                                     + "; ".join(f"{name} is {own[name]}, and {settings[name]} in these" for name in different) + ".")
                for direction, chains in works.items():
                    chains.append([file[name] for name in sorted(file.files) if name.startswith(direction)])
        works = {direction: jobs[0] if len(jobs) == 1 else [np.concatenate(job) for job in jobs] for direction, jobs in works.items()}
        return cls(works["forward"], works["reverse"], **settings)

    def plot(self, path: str, title: str = "", dpi: int = 150) -> bool:
        """
        Draw the works of both directions, and the line that the theorem demands with what was found.

        Returns
        -------
        bool
            False, with a warning and without a file, if matplotlib is not installed, or if no work of one direction is a number.
        """
        if not math.isfinite(self.deltaG):
            warnings.warn(f"{self._failures()}: there are no works to draw.", UserWarning, stacklevel=2)
            return False
        try:
            import matplotlib                                        # noqa: F401
        except ImportError:
            warnings.warn("matplotlib is not installed, so the works are not drawn (pip install matplotlib).", UserWarning, stacklevel=2)
            return False
        self._figure(title).savefig(path, dpi=dpi, facecolor="white")
        return True

    def _figure(self, title: str) -> Any:
        from matplotlib.figure import Figure
        blue, orange, ink, grey, faint = "#257de0", "#d9730d", "#191919", "#666666", "#dcdcdc"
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
        left.axvline(self.deltaG, color=grey, linestyle=(0, (4, 2.5)), linewidth=1.1)
        left.set_title("Works", loc="left", fontsize=9, fontweight="bold", color=ink)
        left.set_title(f"ΔG {self.deltaG:.2f} ± {self.deltaGSD:.2f} kJ/mol".replace("-", "−"), loc="right", fontsize=8, color=grey)
        left.margins(y=0.14)
        lowest, highest = max(there.min(), back.min()), min(there.max(), back.max())         # (the works that both directions have)
        if highest > lowest:
            edges = np.linspace(lowest, highest, 9)
            middles, width = 0.5 * (edges[1:] + edges[:-1]), edges[1] - edges[0]
            counts = [np.histogram(works, bins=edges)[0] for works in (there, back)]
        both = (counts[0] > 0) & (counts[1] > 0)
        line = np.array([edges[0] - 9 * width, edges[-1] + 9 * width])
        right.plot(line, line - self.deltaG, color=grey, linestyle=(0, (4, 2.5)), linewidth=1.1)
        if both.any():
            forward, reverse = counts[0][both], counts[1][both]
            ratio = self._RT * np.log(forward / len(there) / (reverse / len(back)))
            right.errorbar(middles[both], ratio, yerr=self._RT * np.sqrt(1.0 / forward + 1.0 / reverse), linestyle="", marker="o", markersize=5.5,
                           markeredgecolor="white", markeredgewidth=0.8, elinewidth=1.2, color=blue)
            right.set(xlim=(middles[both][0] - 1.5 * width, middles[both][-1] + 1.5 * width))
            span = middles[both][[0, -1]] - self.deltaG
            right.set_ylim(min(span[0], (ratio - 2 * self._RT).min()) - width, max(span[1], (ratio + 2 * self._RT).max()) + width)
        right.set_title("Crooks' theorem", loc="left", fontsize=9, fontweight="bold", color=ink)
        right.set_title("too little overlap for a slope" if self.obeyed is None else f"slope {self.slope:.2f} ± {self.slopeSD:.2f}", loc="right", fontsize=8, color=grey)
        start = max(right.get_xlim()[0], right.get_ylim()[0] + self.deltaG)                  # (the line has its name where it enters the panel)
        right.annotate("slope 1", (start, start - self.deltaG), xytext=(26, 2), textcoords="offset points", fontsize=8, color=grey)
        for panel, name in ((left, "density (mol/kJ)"), (right, "RT ln[P$_\\mathrm{f}$(W) / P$_\\mathrm{r}$(−W)] (kJ/mol)")):
            panel.set_xlabel("work W (kJ/mol)", fontsize=8, color=ink)
            panel.set_ylabel(name, fontsize=8, color=ink)
            panel.grid(color=faint, linewidth=0.8)
            panel.set_axisbelow(True)
            panel.spines[["top", "right"]].set_visible(False)
            panel.spines[["left", "bottom"]].set_color(grey)
            panel.tick_params(labelsize=8, length=3, color=grey, labelcolor=ink)
        if title:
            figure.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=ink)
        return figure


def crooksTest(simulation: "CpHSimulation", protonatedState: int, deprotonatedState: int, *, siteIndex: int = 0, chains: int = 8,
               numSamples: int = 25, sampleInterval: int = 5000, equilibrationSteps: int = 50_000,
               progress: Optional[Callable[[int, int], None]] = None) -> CrooksTest:
    """
    Put the switch of a simulation to the test: run it between two protonation states in both directions, from equilibrium.

    The acceptance criterion takes the switch for a reversible one that starts from equilibrium. If it is, the works obey Crooks'
    theorem (:class:`CrooksTest`), with a slope of 1 and the free energy that :func:`chargingFreeEnergyMBAR` finds for the same two states. This is
    the test for a switch of your own, a force field of your own, or a system in which something else than the solvent has to follow the charge: a
    side chain, a metal ion. No move is made, and the pH and the reference energies do not matter.

    Each chain goes from new velocities through ``equilibrationSteps`` in the state that the switch starts from, and has then one switch in every
    ``sampleInterval`` steps. The chains follow one another, forward and back in turn, so their scatter knows nothing of motions that take longer than
    that equilibration: of a side chain that turns once in some nanoseconds. For these, run the test in several jobs that begin from different structures and
    put them together with :meth:`CrooksTest.load`. The simulation is put back as it was at the end. The default length is 20 ns of dynamics for a
    switch of 40 ps, half an hour on a recent GPU for a model compound.

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation, with an NCMC engine and positions that have relaxed. The other sites stay in the states that they are in.
    protonatedState, deprotonatedState : int
        The two states of the site, as for :func:`chargingFreeEnergyMBAR`. :func:`channelEdges` tells which make a channel.
    siteIndex : int, default=0
        The titration site.
    chains : int, default=8
        How many chains to run in each direction. The error comes from the scatter between them.
    numSamples : int, default=25
        The switches of each chain.
    sampleInterval : int, default=5000
        The steps of dynamics before each switch.
    equilibrationSteps : int, default=50000
        The steps of dynamics at the start of each chain. The solvent, and whatever else follows the charge, has to be in equilibrium with the
        state by then: a slope below or above 1 that comes back to 1 with a longer equilibration says that it was not.
    progress : callable, optional
        Called as ``progress(done, total)`` after each switch: ``lambda done, total: print(done, "of", total, flush=True)``.

    Returns
    -------
    CrooksTest
        The works, the slope, the free energy and what a move costs. A switch that comes apart is counted, and the test goes on.

    Raises
    ------
    TypeError
        If the simulation has the hybrid engine, whose moves are no switches.

    Warns
    -----
    UserWarning
        If the box stays at another volume than the one at 1 bar, as one that ``addSolvent`` has just packed: the free energy is then that of this box.
    """
    _warnOfLooseBox(simulation)
    works, = _sampledWorks([simulation], protonatedState, deprotonatedState, siteIndex, chains, numSamples, sampleInterval, equilibrationSteps, progress)
    return works


def scanSwitch(makeSimulation: Callable[["NCMCEngine"], "CpHSimulation"], engines: Mapping[str, "NCMCEngine"], protonatedState: int,
               deprotonatedState: int, *, siteIndex: int = 0, chains: int = 8, numSamples: int = 25, sampleInterval: int = 5000,
               equilibrationSteps: int = 50_000, titrationInterval: Optional[int] = None, numSites: Optional[int] = None,
               progress: Optional[Callable[[int, int], None]] = None, verbose: bool = True) -> Dict[str, CrooksTest]:
    """
    Compare switches of different length or make, to choose the one that is worth its time.

    Every engine runs its switch from the same configurations, which the first one's simulation samples, so that they differ by the switch
    alone. A longer switch dissipates less and is accepted more often, and it costs more: the number to look at is
    :meth:`CrooksTest.acceptedPerNanosecond`. ::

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
        Makes the simulation for an engine: of the same system each time, with its positions set. Each needs a ``System``, an integrator and sites
        of its own (``modeller.getTitrationSites()`` gives new ones at each call).
    engines : dict
        The engines by the names that they shall have in the table.
    protonatedState, deprotonatedState, siteIndex, chains, numSamples, sampleInterval, equilibrationSteps, progress
        As for :func:`crooksTest`.
    titrationInterval, numSites : int, optional
        The steps between two sweeps and the number of titration sites of the runs that the engine is for, where these are not those of the
        simulations (:meth:`CrooksTest.acceptedPerNanosecond`).
    verbose : bool, default=True
        Print the table, and before it how far the scan is, at every tenth part.

    Returns
    -------
    dict
        ``{name: CrooksTest}``.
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
        warnings.warn(f"The box of this simulation has not relaxed: {loose}. The free energy will be that of this box, which is 4.6 kJ/mol off for a cysteine "
                      f"in one that addSolvent has just packed. Let it relax with a barostat (pressure= and equilibrationSteps= of buildSolvatedModelCompound).",
                      UserWarning, stacklevel=3)


def _sampledWorks(simulations: Sequence["CpHSimulation"], protonatedState: int, deprotonatedState: int, siteIndex: int, chains: int, numSamples: int,
                  sampleInterval: int, equilibrationSteps: int, progress: Optional[Callable[[int, int], None]]) -> List[CrooksTest]:
    """The works of each simulation's switch, from configurations that the first of them samples."""
    first = simulations[0]
    if any(_isHybrid(simulation) for simulation in simulations):
        raise TypeError("The moves of the hybrid engine are no switches: their work is the GB energy of one configuration in two states.")
    if len({fingerprintOf(simulation) for simulation in simulations}) > 1:
        raise ValueError("makeSimulation has to give a simulation of the same system for each engine: they start from the same configurations.")
    generator = random.Random(f"{first.seed} crooks {first.currentStep}")
    works: List[Dict[int, List[List[float]]]] = [{protonatedState: [], deprotonatedState: []} for _ in simulations]
    done, total = 0, 2 * chains * numSamples
    with contextlib.ExitStack() as after:
        for simulation in simulations:
            after.enter_context(_putBack(simulation))
            simulation._followIntegrator()                           # (as before every sweep: its step size may have been changed since it was made)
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
                        if simulation is not first:                  # (the box first: positions are of a box)
                            simulation.context.setPeriodicBoxVectors(*now.getPeriodicBoxVectors())
                            simulation.context.setPositions(now.getPositions(asNumpy=True))
                            simulation.context.setVelocities(now.getVelocities(asNumpy=True))
                        move = simulation.titration.ncmcMove
                        try:
                            work, before = move.run(proposal)
                        except mm.OpenMMException as error:          # (the move has put everything back)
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
    What the works of a switch are of: the site, its two states, those of the other sites, the engine, the water, whether there are ions, and a number for the
    molecules in the box and the parameters of the states.

    How many waters and ions there are does not count. Jobs that begin from different structures of one molecule have a different number of them each, and say
    the same here.
    """
    site, residues = simulation.titrationSites[siteIndex], [] if simulation.topology is None else list(simulation.topology.residues())
    others = [str(other.currentState) for k, other in enumerate(simulation.titrationSites) if k != siteIndex]
    solutes = [residue for residue in residues if residue.name not in WATER_RESIDUE_NAMES]
    molecules = [residue.name for residue in solutes if len(list(residue.atoms())) > 1]
    water, words = waterModelOf(simulation.topology, simulation.system) if len(solutes) < len(residues) else ("no water", "")
    parameters = [(atom.name, repr(atom.nonbondedParams)) for state in (protonatedState, deprotonatedState) for atom in site.protonationStates[state].atoms]
    number = hashlib.sha256(repr((molecules, parameters, None if water else words)).encode("utf-8")).hexdigest()[:12]
    return (f"{site.referenceKey} (residue {site.residueIndex}), state {protonatedState} to {deprotonatedState}"
            + (f" beside sites in state {', '.join(others)}" if others else "") + f", {simulation.engine!r}, in {water or 'a water of its own'}"
            + (" with ions" if len(molecules) < len(solutes) else "") + f", molecules {number}")


@contextlib.contextmanager
def _putBack(simulation: "CpHSimulation") -> Iterator[None]:
    """Leave a simulation as it was: where its atoms are, its clock and its states. Its reporters hear nothing meanwhile."""
    before = simulation.context.getState(getPositions=True, getVelocities=True, getParameters=False)
    states, reporters = [site.currentState for site in simulation.titrationSites], list(simulation.reporters)
    simulation.reporters.clear()
    try:
        yield
    finally:
        simulation.reporters.extend(reporters)
        simulation.setProtonationStates(states)
        simulation.context.setState(before)                          # (its time and step count as well)


def _chains(works: Iterable[Any]) -> List[np.ndarray]:
    """The works of one direction, an array for each chain. Numbers that are given as they are, are one chain."""
    works = list(works)
    return [np.asarray(own, dtype=float) for own in ([works] if works and np.ndim(works[0]) == 0 else works) if len(own)]


def _sound(chains: Sequence[np.ndarray]) -> np.ndarray:
    """The works of all chains together, without those that are no numbers."""
    works = np.concatenate(chains) if chains else np.zeros(0)
    return works[np.isfinite(works)]


def _pieces(chains: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Some ten pieces of the chains of a direction."""
    each = max(2, math.ceil(10 / len(chains)))
    return [piece for works in chains for piece in np.array_split(works, min(each, len(works)))]


def _slope(there: np.ndarray, back: np.ndarray) -> float:
    """
    The slope of ``ln(P_forward(W) / P_reverse(-W))`` against ``W`` (both in RT), by logistic regression.

    ``back`` holds the works of the reverse switch with their sign changed. Of the works at one ``W``, the part that comes from the forward
    switches is a logistic function of ``W``, whose slope is the one that is looked for (Shirts et al., Phys. Rev. Lett. 2003, 91, 140601,
    where it is taken to be 1).
    """
    if there.min() >= back.max() or there.max() <= back.min():
        return math.nan                                              # (any slope is steep enough for works that do not overlap)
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
