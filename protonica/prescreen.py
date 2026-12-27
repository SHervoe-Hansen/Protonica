"""
prescreen.py: A two-stage acceptance for titration moves. Its first stage is a Metropolis test with
an inherent pKa, so that the nonequilibrium switch is run only for changes that have a chance of
being accepted.

This is the two-step inherent-pKa algorithm of Chen and Roux (J. Chem. Theory Comput. 11, 3919,
2015), as implemented in NAMD (Radak et al., J. Chem. Theory Comput. 13, 5933, 2017). It is written
here as a delayed-acceptance move. Stage 1 decides from the protonation states and the pH alone
whether the switch is run. Stage 2 accepts a switch that was run with the exact ratio, corrected by
the stage-1 probability of the reverse move.

The product of the two stages is the factorized Metropolis probability of Chen and Roux. The sampled
ensemble is therefore the same for any inherent pKa and any leniency. These two settings only
determine how many switches are run and how much acceptance is lost because the test is split.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: The University of Osaka

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Stefan Hervø-Hansen"

import math
import numbers
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Tuple, Union

from .moves import Proposal
from .titration_data import TitrationSite, _toggling_protons

LN10 = math.log(10.0)

#: The inherent pKa of one site. It is either one value for every titratable proton of the site, or
#: one value for each proton name. The names are the keys that the residue has in ``pKa.json``
#: (``{"HD1": 6.5, "HE2": 7.1}`` for histidine).
InherentPKa = Union[float, Mapping[str, float]]


class _FrozenDict(dict):
    """
    A dict that cannot be changed after it was created.

    It is equal to a plain dict with the same items, it is hashable, and it is serialized as a dict.
    A copy or an unpickled object has the same class.
    """
    __slots__ = ()

    def __init__(self, *args, **kwargs):
        if len(self):
            self._frozen()
        super().__init__(*args, **kwargs)

    def _frozen(self, *args, **kwargs):
        raise TypeError("InherentPKaPrescreen.inherentPKa is read-only. Create a new InherentPKaPrescreen to "
                        "change it.")

    __setitem__ = __delitem__ = __ior__ = _frozen
    clear = pop = popitem = setdefault = update = _frozen

    def __hash__(self):
        return hash(frozenset(self.items()))

    def __reduce__(self):
        return (self.__class__, (dict(self),))


@dataclass(frozen=True)
class InherentPKaPrescreen:
    """
    Pre-screen titration moves with an inherent pKa before the switch is run (two-step scheme).

    For a proposed change, ``nu_i`` are the occupancy changes of the toggling protons. The inherent
    chemical term is

        b = sum_i nu_i kT ln10 (pH - pKa_i^(inh)),

    which is the pH part of the acceptance bias, with the inherent pKa in place of the reference pKa
    and without the reference free energies. Stage 1 runs the switch with the probability

        g = min{1, exp(c - b/kT)},

    where ``c`` is the leniency. A move that is stopped there is rejected, and its velocities are
    treated like those of any other rejected move. Stage 2 accepts a switch that was run with the
    probability ``min{1, R g_rev/g}``, where ``R`` is the ordinary acceptance ratio. The stage-1
    probability of the reverse move is ``g_rev = min{1, exp(c + b/kT)}``.

    With ``leniencyKT = 0`` and the reference pKa as inherent pKa, this is exactly the inherent-pKa
    algorithm of Chen and Roux (2015) and NAMD (Radak et al., 2017). The product of the two stages
    is then ``min{1, e^{-b/kT}} min{1, R e^{+b/kT}}``, whatever the sign of ``b``. This is the
    factorized Metropolis probability, and the inherent pKa cancels in the product.

    Attributes
    ----------
    leniencyKT : float, default=0.0
        The leniency ``c`` of the first stage, in units of kT. Zero gives the two-step scheme of the
        literature.

        A product of two Metropolis factors is never larger than the single test on their sum.
        Without leniency, some acceptance is therefore lost whenever the chemical term and the work
        act in opposite directions. This happens for a chemically unfavorable change that would be
        accepted because of its work, and for a favorable change that the work makes unfavorable. A
        leniency restores the single test for ``|b| <= c kT``, for both signs of ``b``. With one to
        two kT, most of the loss is recovered, and only a few more switches are run. The leniency
        does not change what is sampled.
    inherentPKa : mapping, default={}
        The inherent pKa values of individual sites. The keys are the indices of the sites, in the
        order of the titration sites of the simulation. A value applies to every titratable proton
        of the site. A mapping from proton names to values sets each channel separately, for example
        the two channels of histidine. A site that is not listed uses the reference pKa of its
        residue type. So does a proton that is missing in the mapping of its site. The keys can also
        be strings of digits (``{"3": 6.2}``), as they are after a JSON round trip.

        The sampled ensemble is the same for any value. The most efficient choice is the true pKa of
        the site (Chen and Roux). An estimate for each site from an equilibration is therefore
        useful here.

        The mapping cannot be changed after the object was created, because a change of the values
        during the sampling would make the chain adaptive. It can still be copied, pickled and
        serialized as a dict. The titration manager checks that every key is the index of one of its
        sites, and that every proton name is one of the titratable hydrogens of that site.

    Notes
    -----
    The pre-screen depends only on the protonation states and the pH, and never on the coordinates.
    It can therefore be evaluated before the switch at no cost, and the correction for the reverse
    move needs no information about the end point.

    It applies to every move whose acceptance ratio the titration manager evaluates. These are
    single-site changes and proton transfers, with both titration engines. Its benefit is the
    switches that are not run. It is therefore most useful if a switch is expensive, as with the
    NCMC engine, and at pH values away from the pKa of a site.
    """

    leniencyKT: float = 0.0
    inherentPKa: Mapping[int, InherentPKa] = field(default_factory=dict)

    def __post_init__(self):
        c = self.leniencyKT
        if (isinstance(c, bool) or not isinstance(c, numbers.Real) or not math.isfinite(c)
                or c < 0.0):
            raise ValueError(f"leniencyKT must be a finite non-negative number, got {c!r}.")
        object.__setattr__(self, "leniencyKT", float(c))
        if self.inherentPKa is not None and not isinstance(self.inherentPKa, Mapping):
            raise TypeError(f"inherentPKa must be a mapping from site index to inherent pKa, got "
                            f"{type(self.inherentPKa).__name__}.")
        clean: Dict[int, InherentPKa] = {}
        for site, value in dict(self.inherentPKa or {}).items():
            is_index = (isinstance(site, numbers.Integral) and not isinstance(site, bool)) or \
                       (isinstance(site, str) and site.isdigit())
            if not is_index:
                raise TypeError(f"The keys of inherentPKa must be site indices (int), got {site!r}.")
            site = int(site)
            if isinstance(value, Mapping):
                entry = {str(k): float(v) for k, v in value.items()}
                if not entry or not all(math.isfinite(v) for v in entry.values()):
                    raise ValueError(f"inherentPKa[{site}] must map proton names to finite "
                                     f"values, got {value!r}.")
                clean[site] = _FrozenDict(entry)
            else:
                v = float(value)
                if not math.isfinite(v):
                    raise ValueError(f"inherentPKa[{site}] must be finite, got {value!r}.")
                clean[site] = v
        object.__setattr__(self, "inherentPKa", _FrozenDict(clean))

    def validate(self, titrationSites: List[TitrationSite]) -> None:
        """
        Check the given inherent pKa values against the sites of a simulation.

        Every key must be the index of a site, and a mapping for single protons may contain only
        titratable hydrogens of that site. The titration manager calls this method once when it is
        created. Without this check, the reference pKa would be used for a wrong site or proton name
        without any warning. Nothing else would show the mistake, because the sampling is exact for
        any value.
        """
        n_sites = len(titrationSites)
        for siteIndex, value in self.inherentPKa.items():
            if not 0 <= siteIndex < n_sites:
                raise ValueError(
                    f"inherentPKa contains site {siteIndex}, but the simulation has {n_sites} titration sites "
                    f"(indices 0 to {n_sites - 1}).")
            if isinstance(value, Mapping):
                site = titrationSites[siteIndex]
                known = sorted(site.getTitratableHydrogens())
                unknown = sorted(set(value) - set(known))
                if unknown:
                    raise ValueError(
                        f"inherentPKa[{siteIndex}] contains the protons {unknown}, which are not titratable "
                        f"hydrogens of {site.residueName} ({known}).")

    # ------------------------------------------------------------------
    # The inherent chemical term of a move
    # ------------------------------------------------------------------

    def inherentPKaOf(self, siteIndex: int, residueName: str, proton: str,
                        pKaMap: Mapping[str, Any]) -> float:
        """
        Return the inherent pKa of one titratable proton.

        If a value was given for the site, this value is returned. Otherwise it is the reference
        value of the residue type. ``residueName`` is the key of the site in the pKa table, which is
        its :attr:`~protonica.titration_data.TitrationSite.referenceKey`.
        """
        override = self.inherentPKa.get(int(siteIndex))
        if override is not None:
            if isinstance(override, Mapping):
                if proton in override:
                    return float(override[proton])
            else:
                return float(override)
        residue = pKaMap["residues"].get(residueName, {})
        pka = residue.get(proton, residue.get("default"))
        if pka is None:
            raise ValueError(
                f"No pKa defined for {residueName}:{proton}, and no inherent pKa given for site "
                f"{siteIndex}.")
        return float(pka)

    def inherentBiasKT(self, proposal: Proposal, titrationSites: List[TitrationSite],
                         pKaMap: Mapping[str, Any], pH: float) -> float:
        """
        Return ``b / kT = sum_i nu_i ln10 (pH - pKa_i^(inh))`` over the toggling protons of
        ``proposal``.

        This is the same sum as in :func:`protonica.titration.protonationBias`, but with the
        inherent pKa and without the reference-energy term. A site that does not change contributes
        nothing. A change in which no proton toggles raises an error, as in that function.
        """
        total = 0.0
        for site_idx, old_idx, new_idx in zip(proposal.sites, proposal.oldStates,
                                              proposal.newStates):
            if old_idx == new_idx:
                continue
            site = titrationSites[site_idx]
            toggling = _toggling_protons(site.protonationStates[old_idx],
                                         site.protonationStates[new_idx])
            if not toggling:
                raise ValueError(
                    f"No titratable proton toggles at site {site_idx} (residue "
                    f"{site.residueName}) for state change {old_idx} -> {new_idx}.")
            for name, nu in toggling:
                pka = self.inherentPKaOf(site_idx, site.referenceKey, name, pKaMap)
                total += nu * LN10 * (pH - pka)
        return total

    # ------------------------------------------------------------------
    # The two stages
    # ------------------------------------------------------------------

    def logStage1(self, inherentBiasKT: float) -> Tuple[float, float]:
        """
        Return the log-probabilities of passing stage 1, for the move and for its reverse.

        Returns
        -------
        tuple of (float, float)
            The two values ``(ln g, ln g_rev)``, where ``g = min{1, exp(c - b/kT)}`` and ``g_rev =
            min{1, exp(c + b/kT)}``. Their difference ``ln g_rev - ln g`` is the correction that
            stage 2 adds to the logarithm of the acceptance ratio.
        """
        return (min(0.0, self.leniencyKT - inherentBiasKT),
                min(0.0, self.leniencyKT + inherentBiasKT))
