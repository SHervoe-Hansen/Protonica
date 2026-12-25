# Protonica examples

This directory collects self-contained scripts that may be copied and adapted as starting points for your
own systems. They are written as OpenMM scripts are, to be read from top to bottom, with what is most often
changed in a block at the top. Each example is kept in its own folder together with a short description, and
is run in that folder.

## Getting started

These are focused calculations that illustrate the core constant-pH workflow: building a solvated
system, setting the solution pH, running constant-pH molecular dynamics, recording the sampled
protonation states, and turning them into titration curves and pKa (`protonica.analysis`). Each is intended as a skeleton that can be
copied and modified for a new system.

| example                                                  | system                                                      |
|----------------------------------------------------------|-------------------------------------------------------------|
| [`model_compound_titration/`](model_compound_titration/) | capped model compound (`ASP` `CYS` `GLU` `HIS` `LYS` `TYR`) at its pKa |
| [`protein_ph_remd/`](protein_ph_remd/)                   | lysozyme over pH −3 to 8 by pH replica exchange (hybrid engine) |

## Anniversary systems

On the anniversary of the project, the first commit was made on 31 July 2025, a new system is
selected and put through the current version of Protonica, both to exercise recently added features
and to reveal where the code can be improved. The system changes from one year to the next, and each
is kept in its own self-contained `anniversary_<system>/` folder.

| year            | folder                                   | system                                |
|-----------------|------------------------------------------|---------------------------------------|
| 2026 · year one | [`anniversary_hewl/`](anniversary_hewl/) | hen egg-white lysozyme (HEWL, `4LYT`) |
