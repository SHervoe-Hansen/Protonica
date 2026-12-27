# Protonica examples

This directory contains self-contained scripts that you can copy and adapt to your own systems. They are written
like OpenMM scripts, so you can read them from top to bottom. The settings that are changed most often are in a
block at the top. Each example has its own folder with a short description, and you run it in that folder.

## Getting started

Each of these examples is a single calculation that shows the main steps of a constant-pH simulation:

1. Build a solvated system.
2. Set the pH of the solution.
3. Run constant-pH molecular dynamics.
4. Record the protonation states.
5. Calculate titration curves and pKa values from the records (`protonica.analysis`).

| example                                                  | system                                                      |
|----------------------------------------------------------|-------------------------------------------------------------|
| [`model_compound_titration/`](model_compound_titration/) | capped model compound (`ASP` `CYS` `GLU` `HIS` `LYS` `TYR`) at its pKa |
| [`protein_ph_remd/`](protein_ph_remd/)                   | lysozyme from pH −3 to 8 with pH replica exchange (hybrid engine) |

## Anniversary systems

The first commit of Protonica was made on 31 July 2025. Every year, on the anniversary of the project, a new
system is simulated with the current version of the code. This tests new features and shows where the code can
be improved. Each system has its own self-contained folder `anniversary_<system>/`.

| year            | folder                                   | system                                |
|-----------------|------------------------------------------|---------------------------------------|
| 2026 (year one) | [`anniversary_hewl/`](anniversary_hewl/) | hen egg-white lysozyme (HEWL, `4LYT`) |
