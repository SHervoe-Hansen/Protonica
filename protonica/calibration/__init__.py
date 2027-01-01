"""
protonica.calibration: Calibrate the reference free energies of a force field, and test what a
constant-pH run depends on.

The acceptance of a protonation move needs the free energy of the deprotonation in the force field,
``Delta G_ref = G(A-) - G(AH)``. It is determined for a model compound, which is the capped residue
alone in water. With the right value, the free energy of the force field itself cancels, and the
compound titrates at its experimental pKa. Protonica comes with the values for amber10 in TIP3P and
for ff19SB in OPC. This package contains the tools to calibrate other force fields and to test
tables and switches:

* :class:`CalibrationCampaign` calibrates a force field in tasks that many jobs can share. The
  command ``protonica calibrate settings.toml`` does the same. :func:`calibrateReferenceEnergies`
  calibrates it in one call. Both take their schedule from a :class:`CalibrationProtocol`.
  :func:`discoverModelCompounds` returns the compounds that come with Protonica, and
  :func:`buildPeptide` builds others.
* :func:`validateReferenceEnergies` tests a table of reference free energies. It titrates the
  compounds with the table and compares the resulting pKa values with the expected ones.
* :func:`crooksTest` tests the nonequilibrium switch of a move with Crooks' theorem, and
  :func:`scanSwitch` compares switches of different length.
* :func:`boxOffset` returns the number of pH units by which the pKa values of a protein are too high
  because of its box.
* A calibration can also be done step by step. :func:`buildSolvatedModelCompound` prepares a
  compound, :func:`channelEdges` returns the pairs of states whose free energies a channel needs,
  and :func:`channelChargingFreeEnergy` samples and combines them. The estimators :func:`bar` and
  :func:`mbar` accept work values and energies from any source.

The guide describes the calibration on the page "Calibrating reference free energies" and the tests
of a switch on the page "Testing the switch".

The calibrated quantity is the free energy of a change of parameters. A proton that leaves stays in
its place as a dummy atom, so no atom appears or disappears. In amber10 only the charges change. In
ff19SB the Lennard-Jones and bonded parameters of a few atoms change as well. The change follows the
same straight path as the switch of a run. The compound is sampled at equilibrium in windows along
this path, and the free energy is estimated with MBAR. If a form has several states, they are
combined into one value. An example is the acid of a carboxylate, which can have its proton on
either oxygen, in a syn or an anti orientation. Histidine has one value for each of its two protons.
Both values start from the doubly protonated form: ``HD1`` is the value for HIP to HIE, and ``HE2``
is the value for HIP to HID.

In each of these cases, the charge of the box changes by one. A value is therefore valid for boxes
like the one in which it was calibrated. The most important property is the number of water
molecules per volume. A table contains this number
(:attr:`~protonica.referenceenergies.ReferenceEnergies.waterDensity`), and
:class:`~protonica.analysis.TitrationCurves` uses it to correct the pKa values of a run in another
box. The page "Net-charge treatment" of the guide gives the size of the effect.

Import everything from this package, as in ``from protonica.calibration import boxOffset``.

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
from ._campaign import CalibrationCampaign, CalibrationTask, CalibrationTaskStatus, main  # main is the command protonica calibrate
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
    # Calibration with many jobs
    "CalibrationCampaign", "CalibrationTask", "CalibrationTaskStatus",
    # A single site, channel or pair of states
    "calibrateSite", "channelChargingFreeEnergy", "macrostateChargingFreeEnergy", "chargingFreeEnergyMBAR",
    "chargingFreeEnergy", "MacrostateReference", "MbarChargingResult",
    # The states of a channel
    "Transformation", "identifyTransformations", "channelMicrostates", "channelEdges", "combineChannel",
    "boltzmannCombineReferenceEnergies", "titratableProtonName", "carboxylateSymmetryReport",
    # Validation by titration
    "validateReferenceEnergies", "ChannelValidation", "titrationFraction", "refineReferenceEnergy",
    # Tests of a switch
    "crooksTest", "CrooksTest", "scanSwitch",
    # The box of a run
    "boxOffset",
    # Estimators
    "bar", "mbar", "mbarWeights", "mbarOverlaps",
    # The hybrid engine
    "hybridMacrostateFreeEnergy", "hybridChargingFreeEnergy", "HybridMacrostateReference",
]
