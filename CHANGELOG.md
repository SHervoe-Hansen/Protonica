# Changelog

Until version 1.0 the names, the defaults and the formats of files may change from one release to the next. What a script has to
follow stands first under each version.

## 0.9.0 (not released yet)

The first public release. Protonica runs constant-pH molecular dynamics with OpenMM, in explicit solvent. It needs Python 3.11 or newer and
OpenMM 8.4 or newer, and has

- titration by nonequilibrium switches (NCMC), which sample the explicit solvent exactly: changes of single sites, proton transfers
  between neighbors, and an optional pre-screen that skips the switches that stand little chance;
- two constant-pH force fields with calibrated reference energies, amber10 in TIP3P and ff19SB in OPC. With ff19SB the chain ends
  titrate as well;
- pH replica exchange, with a trajectory for each pH afterwards;
- titration curves and pKa with their errors, in Python and by the command `protonica analyze`. They are corrected for the water that
  the box of a protein lacks;
- the calibration of a force field or a residue of your own, by the command `protonica calibrate`, and tests of whether a switch is
  right and how long it should be;
- the hybrid explicit/implicit-solvent scheme of Amber, as a legacy engine to compare with.

What is not there or not known yet:

- ff19SB is calibrated and checked with model compounds. No protein has been titrated with it so far.
- Ligands: the states and charges of a molecule of your own have to be written into the force field's XML by hand.
- The box of a run becomes charged when protons come and go. A co-ion that keeps it neutral is planned.

(Versions that call themselves 0.1.0 are development versions from before the release.)
