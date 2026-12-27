"""
prescreen.py: a two-stage acceptance for titration moves whose first stage is a Metropolis test on
an inherent pKa, so that the nonequilibrium switch is run only for the changes that stand a chance.

This is the two-step inherent-pKa algorithm of Chen and Roux (J. Chem. Theory Comput. 11, 3919,
2015), as implemented in NAMD (Radak et al., J. Chem. Theory Comput. 13, 5933, 2017), written as a
delayed-acceptance move. Stage 1 decides, from the protonation states and the pH alone, whether the
switch is run; stage 2 accepts the switch that was run with the exact ratio corrected by the stage-1
probability of the reverse move. The product of the two stages is the factorized Metropolis
probability of Chen and Roux, so the sampled ensemble is unchanged for ANY inherent pKa and any
leniency; both only decide how many switches are run and how much acceptance the split costs.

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

#: The inherent pKa of one site. Either one value for every titratable proton of the site, or one
#: per proton name, with the keys of the residue's entry in ``pKa.json``
#: (``{"HD1": 6.5, "HE2": 7.1}`` for histidine).
InherentPKa = Union[float, Mapping[str, float]]


class _FrozenDict(dict):
    """
    A dict that refuses every change after construction. It compares equal to a plain dict with
    the same items, is hashable, serializes as a dict, and copies and pickles as itself.
    """
    __slots__ = ()

    def __init__(self, *args, **kwargs):
        if len(self):
            self._frozen()
        super().__init__(*args, **kwargs)

    def _frozen(self, *args, **kwargs):
        raise TypeError("InherentPKaPrescreen.inherent_pka is read-only; build a new "
                        "InherentPKaPrescreen to change it.")

    __setitem__ = __delitem__ = __ior__ = _frozen
    clear = pop = popitem = setdefault = update = _frozen

    def __hash__(self):
        return hash(frozenset(self.items()))

    def __reduce__(self):
        return (self.__class__, (dict(self),))


@dataclass(frozen=True)
class InherentPKaPrescreen:
    """
    Pre-screen titration moves on an inherent pKa before running the switch (two-step scheme).

    For a proposed change with occupancy changes ``nu_i`` of the toggling protons, the inherent
    chemical term is

        b = sum_i nu_i kT ln10 (pH - pKa_i^(inh)),

    the pH part of the acceptance bias with the inherent pKa in place of the reference pKa and
    without the reference free energies. Stage 1 runs the switch with probability

        g = min{1, exp(c - b/kT)},

    and a move stopped there is rejected with the usual rejected-move velocity protocol; stage 2
    accepts a switch that was run with ``min{1, R g_rev/g}``, where ``R`` is the ordinary acceptance
    ratio and ``g_rev = min{1, exp(c + b/kT)}`` the stage-1 probability of the reverse move. With
    ``leniency_kT = 0`` and the reference pKa as inherent pKa this is exactly the inherent-pKa
    algorithm of Chen and Roux (2015) and NAMD (Radak et al., 2017): the product of the two stages
    is ``min{1, e^{-b/kT}} min{1, R e^{+b/kT}}`` whatever the sign of ``b``, the factorized
    Metropolis probability, and the inherent pKa cancels in the product.

    Attributes
    ----------
    leniency_kT : float, default=0.0
        Leniency ``c`` of the first stage, in units of kT. Zero reproduces the two-step scheme of
        the literature. A product of two Metropolis factors is never larger than the single test on
        their sum, so at zero leniency the split gives away acceptance whenever the chemical term
        and the work pull in opposite directions: a chemically unfavorable change the switch would
        have carried, and a favorable one the switch makes uphill. A leniency restores the one-piece
        test for ``|b| <= c kT`` on either side, and one to two kT recovers most of what is lost at
        a small cost in switches run. It does not change what is sampled.
    inherent_pka : mapping, default={}
        Per-site inherent pKa values, keyed by site index (the position of the site in the
        simulation's titration sites). A value applies to every titratable proton of the site; a
        mapping from proton name to value sets each channel (e.g. the two histidine channels). Sites
        not listed use the reference pKa of their residue type, and so does a proton of a listed
        site that its per-proton mapping does not name. Keys may be digit strings (``{"3": 6.2}``,
        as a JSON round trip gives them). Any value leaves the sampled
        ensemble unchanged; the true pKa of the site is the most efficient choice (Chen and Roux),
        which is why a per-site estimate from an equilibration is worth passing in. The mapping is
        read-only once built (it still copies, pickles and serializes as a dict), since changing the
        values while sampling would make the chain adaptive; the titration manager checks that
        every key names one of its sites and every proton name one of that site's titratable
        hydrogens.

    Notes
    -----
    The screen depends on the protonation states and the pH only, never on the coordinates, so it
    can be evaluated before the switch at no cost, and the correction of the reverse move needs no
    end-point information. It applies to any move whose acceptance ratio the titration manager
    evaluates, single-site changes and proton transfers alike, and to both titration engines; its
    saving is the switches it does not run, so it pays off where the switch is expensive, i.e. for
    the NCMC engine, at pH values away from a site's pKa.
    """

    leniency_kT: float = 0.0
    inherent_pka: Mapping[int, InherentPKa] = field(default_factory=dict)

    def __post_init__(self):
        c = self.leniency_kT
        if (isinstance(c, bool) or not isinstance(c, numbers.Real) or not math.isfinite(c)
                or c < 0.0):
            raise ValueError(f"leniency_kT must be a finite non-negative number, got {c!r}.")
        object.__setattr__(self, "leniency_kT", float(c))
        if self.inherent_pka is not None and not isinstance(self.inherent_pka, Mapping):
            raise TypeError(f"inherent_pka must be a mapping from site index to inherent pKa, got "
                            f"{type(self.inherent_pka).__name__}.")
        clean: Dict[int, InherentPKa] = {}
        for site, value in dict(self.inherent_pka or {}).items():
            is_index = (isinstance(site, numbers.Integral) and not isinstance(site, bool)) or \
                       (isinstance(site, str) and site.isdigit())
            if not is_index:
                raise TypeError(f"inherent_pka is keyed by site index (an int), got {site!r}.")
            site = int(site)
            if isinstance(value, Mapping):
                entry = {str(k): float(v) for k, v in value.items()}
                if not entry or not all(math.isfinite(v) for v in entry.values()):
                    raise ValueError(f"inherent_pka[{site}] must map proton names to finite "
                                     f"values, got {value!r}.")
                clean[site] = _FrozenDict(entry)
            else:
                v = float(value)
                if not math.isfinite(v):
                    raise ValueError(f"inherent_pka[{site}] must be finite, got {value!r}.")
                clean[site] = v
        object.__setattr__(self, "inherent_pka", _FrozenDict(clean))

    def validate(self, titration_sites: List[TitrationSite]) -> None:
        """
        Check the overrides against the sites of a simulation.

        Every key must be the index of a site, and a per-proton mapping may name only titratable
        hydrogens of that site. The titration manager calls this once when it is built: a misnamed
        site or proton would otherwise fall back to the reference pKa in silence, since the chain
        is exact for any value.
        """
        n_sites = len(titration_sites)
        for site_index, value in self.inherent_pka.items():
            if not 0 <= site_index < n_sites:
                raise ValueError(
                    f"inherent_pka names site {site_index}, but the simulation has {n_sites} "
                    f"titration sites (indices 0 to {n_sites - 1}).")
            if isinstance(value, Mapping):
                site = titration_sites[site_index]
                known = sorted(site.getTitratableHydrogens())
                unknown = sorted(set(value) - set(known))
                if unknown:
                    raise ValueError(
                        f"inherent_pka[{site_index}] names protons {unknown}, which are not "
                        f"titratable hydrogens of {site.residue_name} ({known}).")

    # ------------------------------------------------------------------
    # The inherent chemical term of a move
    # ------------------------------------------------------------------

    def inherent_pka_of(self, site_index: int, residue_name: str, proton: str,
                        pka_map: Mapping[str, Any]) -> float:
        """
        The inherent pKa of one titratable proton: the override for the site if any, else the
        reference value of the residue type (``residue_name``: the site's pKa-table key, its
        :attr:`~protonica.titration_data.TitrationSite.reference_key`).
        """
        override = self.inherent_pka.get(int(site_index))
        if override is not None:
            if isinstance(override, Mapping):
                if proton in override:
                    return float(override[proton])
            else:
                return float(override)
        residue = pka_map["residues"].get(residue_name, {})
        pka = residue.get(proton, residue.get("default"))
        if pka is None:
            raise ValueError(
                f"No pKa defined for {residue_name}:{proton}, and no inherent pKa given for site "
                f"{site_index}.")
        return float(pka)

    def inherent_bias_kT(self, proposal: Proposal, titration_sites: List[TitrationSite],
                         pka_map: Mapping[str, Any], pH: float) -> float:
        """
        ``b / kT = sum_i nu_i ln10 (pH - pKa_i^(inh))`` over the toggling protons of ``proposal``.

        Mirrors :func:`protonica.titration.protonation_bias` without the reference-energy term and
        with the inherent pKa; a site that does not change contributes nothing, and a change
        between placements of the same proton (no toggling proton) is an error as there.
        """
        total = 0.0
        for site_idx, old_idx, new_idx in zip(proposal.sites, proposal.old_states,
                                              proposal.new_states):
            if old_idx == new_idx:
                continue
            site = titration_sites[site_idx]
            toggling = _toggling_protons(site.protonation_states[old_idx],
                                         site.protonation_states[new_idx])
            if not toggling:
                raise ValueError(
                    f"No titratable proton toggles at site {site_idx} (residue "
                    f"{site.residue_name}) for state change {old_idx} -> {new_idx}.")
            for name, nu in toggling:
                pka = self.inherent_pka_of(site_idx, site.reference_key, name, pka_map)
                total += nu * LN10 * (pH - pka)
        return total

    # ------------------------------------------------------------------
    # The two stages
    # ------------------------------------------------------------------

    def log_stage1(self, inherent_bias_kT: float) -> Tuple[float, float]:
        """
        Log-probabilities of passing stage 1, for the move and for its reverse.

        Returns
        -------
        tuple of (float, float)
            ``(ln g, ln g_rev)`` with ``g = min{1, exp(c - b/kT)}`` and
            ``g_rev = min{1, exp(c + b/kT)}``; their difference ``ln g_rev - ln g`` is the
            correction stage 2 adds to the log acceptance ratio.
        """
        return (min(0.0, self.leniency_kT - inherent_bias_kT),
                min(0.0, self.leniency_kT + inherent_bias_kT))
