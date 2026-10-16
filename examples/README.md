# Protonica examples

This directory collects self-contained scripts, written in an instructive OpenMM/Protonica style,
that may be copied and adapted as starting points for your own systems. Each example is kept in its
own folder together with a short description.

## Getting started

These are focused calculations that illustrate the core constant-pH workflow: building a solvated
system, setting the solution pH, running constant-pH molecular dynamics, recording the sampled
protonation states, and turning them into titration curves and pKa (`protonica.analysis`). Each is intended as a skeleton that can be
copied and modified for a new system.

| example                                                  | system                                                      |
|----------------------------------------------------------|-------------------------------------------------------------|
| [`model_compound_titration/`](model_compound_titration/) | capped model compound (`ASP` `CYS` `GLU` `HIS` `LYS` `TYR`), either engine |
| [`protein_ph_remd/`](protein_ph_remd/)                   | lysozyme over pH −3 to 8 by pH replica exchange (hybrid engine) |

## Anniversary systems

On the anniversary of the project, the first commit was made on 31 July 2025, a new system is
selected and put through the current version of Protonica, both to exercise recently added features
and to reveal where the code can be improved. The system changes from one year to the next, and each
is kept in its own self-contained `anniversary_<system>/` folder.

| year            | folder                                   | system                                |
|-----------------|------------------------------------------|---------------------------------------|
| 2026 · year one | [`anniversary_hewl/`](anniversary_hewl/) | hen egg-white lysozyme (HEWL, `4LYT`) |
