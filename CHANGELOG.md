# Changelog

Until version 1.0, names, defaults and file formats may change from one release to the next. The changes that
you have to make in your scripts are listed first under each version.

## 0.10.0 (not released yet)

No changes yet.

## 0.9.0 (January 2027)

This is the first public release. Protonica runs constant-pH molecular dynamics with OpenMM, in explicit
solvent. It needs Python 3.11 or newer and OpenMM 8.4 or newer. It contains:

- Titration with nonequilibrium switches (NCMC), which sample the explicit-solvent ensemble exactly. A move
  changes a single site or transfers a proton between two neighbors. An optional pre-screen skips the switches
  that have little chance of being accepted.
- Two constant-pH force fields with calibrated reference energies, amber10 in TIP3P water and ff19SB in OPC
  water. With ff19SB, the chain ends can titrate as well.
- pH replica exchange. After a run, the trajectories of the replicas can be sorted into one trajectory for each
  pH.
- Titration curves and pKa values with their errors, in Python and with the command `protonica analyze`. The pKa
  values are corrected for the water that a protein displaces from its box.
- The calibration of your own force field or residue, with the command `protonica calibrate`. There are also
  tests that show whether a switch is correct and how long it should be.
- The hybrid explicit/implicit-solvent scheme of Amber, as a legacy engine for comparison.

The following is still missing or not known yet:

- ff19SB has been calibrated and checked with model compounds, but only one protein has been titrated with it so
  far. This is lysozyme, in the example for pH replica exchange.
- To titrate a ligand or another molecule of your own, you have to write its protonation states and charges into
  the XML file of the force field yourself.
- The box of a run becomes charged when protons are bound or released. A co-ion that keeps the box neutral is
  planned.

Versions with the number 0.1.0 are development versions from before this release.
