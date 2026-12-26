"""
protonica.calibration: Measure the reference free energies of a force field, and test what a constant-pH run rests on.

The acceptance of a protonation move needs the free energy of the deprotonation in the force field, ``Delta G_ref =
G(A-) - G(AH)``, measured on a model compound: the residue between caps, alone in water. With the right value the
force field's own free energy cancels, and the compound titrates at its experimental pKa. Protonica comes with the values
for amber10 in TIP3P and for ff19SB in OPC. Here are the tools for any other force field, and for the tests:

* **The energies of a force field**: :class:`CalibrationCampaign`, or ``protonica calibrate settings.toml``, measures them in
  tasks that many jobs share, and :func:`calibrateReferenceEnergies` in one call. :class:`CalibrationProtocol` is the schedule of
  both. :func:`discoverModelCompounds` has the compounds that come with Protonica, and :func:`buildPeptide` builds others.
* **Is a table right?** :func:`validateReferenceEnergies` titrates the compounds with it, and compares the pKa that come out with
  those that should.
* **Is a switch right, and how long should it be?** :func:`crooksTest` puts it to the test of Crooks' theorem, and
  :func:`scanSwitch` compares switches of different length.
* **What does the box do?** :func:`boxOffset` tells by how many pH units the pKa of a protein come out too high in its box.
* **Step by step**: :func:`buildSolvatedModelCompound` prepares a compound, :func:`channelEdges` names the pairs of states
  whose free energies a channel needs, and :func:`channelChargingFreeEnergy` samples and combines them. The estimators
  :func:`bar` and :func:`mbar` take works and energies of any origin.

The guide has a page for the energies, "Calibrating reference free energies", and one for the switch, "Testing the switch".

What is measured is the free energy of a change of parameters. The proton that leaves stays in its place as a dummy atom, so no
atom appears or vanishes: in amber10 the charges change, in ff19SB the Lennard-Jones and bonded parameters of a few
atoms as well, along the same straight path that the switch of a run takes. The energy is sampled at equilibrium in windows along
that path, and estimated by MBAR. A form that has several states is combined into one value: the acid of a carboxylate has its
proton on either oxygen, syn or anti. The two protons of histidine have a value each, counted from the doubly protonated form:
``HD1`` for HIP to HIE, and ``HE2`` for HIP to HID.

The charge of the box changes by one with each of these, so a value belongs to boxes like the one that it was measured in, above
all with the same number of water molecules per volume. A table records that number
(:attr:`~protonica.referenceenergies.ReferenceEnergies.waterDensity`), and :class:`~protonica.analysis.TitrationCurves`
corrects the pKa of a run in another box for it. "Net-charge treatment", in the guide, has the sizes.

Everything is imported from here: ``from protonica.calibration import boxOffset``.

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
