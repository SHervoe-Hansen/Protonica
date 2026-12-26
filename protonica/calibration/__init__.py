"""
protonica.calibration: Estimate the model-compound reference deprotonation free energies
(``Delta G_ref``) that constant-pH MD needs, and validate them by titration.

Every titratable-proton term in the semi-grand acceptance carries a reference free energy
``Delta G_ref(A-,i) = G_ref(A-) - G_ref(AH)`` -- the force field's free energy of the
DEPROTONATED model compound relative to the PROTONATED one, in explicit solvent (see
``protonica/data/reference_energies``). With the correct value, the model compound titrates at its
experimental pKa (Henderson-Hasselbalch): ``Delta G_ref`` exactly cancels the force field's
intrinsic protonation free energy, so the macrostate populations are governed by pKa and pH
alone. Until calibrated these are placeholder ``0.0``.

Everything is imported from here (``from protonica.calibration import boxOffset``); the files behind it are divided by
subject. There are two halves:

* **Estimator (B)** -- :func:`calibrateSite`, built on :func:`chargingFreeEnergyMBAR` and
  :func:`macrostateChargingFreeEnergy` (with :func:`chargingFreeEnergy` / :func:`bar` as a
  lower-level cross-check). The dummy-proton model keeps every atom in every state, so the
  transformation is a change of parameters along the SAME linear path the NCMC switch uses (the
  site's globals, :meth:`protonica.offsets.ProtonationLambdas.interpolated`, scaled 1-4 exceptions
  included): of the charges alone in amber10, and in ff19SB of the Lennard-Jones parameters and the
  bonded terms of the few atoms whose type changes as well. There is no softcore and no endpoint
  singularity. The free energy is estimated by equilibrium sampling at a ladder of lambda
  windows and the multistate Bennett acceptance ratio (:func:`mbar`); a channel represented by
  several protonated microstates (a carboxylate's four syn/anti x OD1/OD2 rotamers) is
  Boltzmann-combined into one macrostate reference energy. ``Delta G_ref`` is that charging free
  energy from the protonated to the deprotonated charge set, referenced -- for multi-proton sites
  -- to the fully protonated form (e.g. HIP->HIE gives HD1, HIP->HID gives HE2).

* **Validator + fine-tune (A)** -- :func:`titrationFraction` / :func:`refineReferenceEnergy`.
  Run constant-pH MD on the model compound at ``pH = pKa`` and confirm that it spends as long in the
  protonated as in the deprotonated form of the channel; any residual bias is removed by a single
  self-consistent update.

Scope note: the net charge changes by +-1 in every transformation, so the estimate depends on the
box that it was made in: on the size of the box, and on the number of water molecules per volume of
the whole box, which sets the potential of the water under a lattice sum. A table records the second
(:attr:`~protonica.referenceenergies.ReferenceEnergies.waterDensity`), and :func:`boxOffset` tells
from it by how many pH units a run in another box comes out too high, which
:class:`~protonica.analysis.TitrationCurves` corrects. The first is not corrected for ("Net-charge
treatment" in the documentation gives the sizes). :func:`buildSolvatedModelCompound` prepares the solvated model-compound
:class:`~protonica.cphsimulation.CpHSimulation` end-to-end (build sites -> solvate -> PME ->
minimize) on any platform, so the whole workflow is runnable on a GPU.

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

from ._box import boxOffset
from ._campaign import CalibrationCampaign, CalibrationTask, CalibrationTaskStatus, main  # (main: the command, protonica calibrate)
from ._channels import (Transformation, boltzmannCombineReferenceEnergies, carboxylateSymmetryReport, channelEdges,
                        channelMicrostates, combineChannel, identifyTransformations, titratableProtonName)
from ._charging import (CalibrationProtocol, HybridMacrostateReference, MacrostateReference, calibrateSite,
                        channelChargingFreeEnergy, chargingFreeEnergy, chargingFreeEnergyMBAR, hybridChargingFreeEnergy,
                        hybridMacrostateFreeEnergy, macrostateChargingFreeEnergy)
from ._compounds import buildSolvatedModelCompound, discoverModelCompounds
from ._estimators import MbarChargingResult, bar, mbar, mbarOverlaps, mbarWeights
from ._peptides import buildPeptide
from ._switching import CrooksTest, crooksTest, scanSwitch
from ._tables import calibrateReferenceEnergies
from ._validation import (ChannelCalibration, ChannelValidation, refineReferenceEnergy, titrationFraction,
                          validateReferenceEnergies)

__all__ = [
    # From structures to a table
    "calibrateReferenceEnergies", "discoverModelCompounds", "buildPeptide", "buildSolvatedModelCompound", "CalibrationProtocol",
    "ChannelCalibration",
    # The same as many jobs
    "CalibrationCampaign", "CalibrationTask", "CalibrationTaskStatus",
    # One site, one channel, one pair of states
    "calibrateSite", "channelChargingFreeEnergy", "macrostateChargingFreeEnergy", "chargingFreeEnergyMBAR",
    "chargingFreeEnergy", "MacrostateReference", "MbarChargingResult",
    # Which states
    "Transformation", "identifyTransformations", "channelMicrostates", "channelEdges", "combineChannel",
    "boltzmannCombineReferenceEnergies", "titratableProtonName", "carboxylateSymmetryReport",
    # The check by titration
    "validateReferenceEnergies", "ChannelValidation", "titrationFraction", "refineReferenceEnergy",
    # The switch
    "crooksTest", "CrooksTest", "scanSwitch",
    # The box of a run
    "boxOffset",
    # Estimators
    "bar", "mbar", "mbarWeights", "mbarOverlaps",
    # The hybrid engine
    "hybridMacrostateFreeEnergy", "hybridChargingFreeEnergy", "HybridMacrostateReference",
]
