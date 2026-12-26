# Protonica

```{raw} html
<style>
  /* The banner below is the wordmark hero, so hide this page's redundant text title.
     It stays in the DOM for the browser tab, footer nav, and screen readers. */
  h1:first-of-type {
    position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0;
    border: 0; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap;
  }
  /* Size the hero banner in CSS (not via the :width: option) so docutils leaves it a plain
     <img> — a scaled image would otherwise be wrapped in a click-to-open-image link. It's
     decorative, so it should not be clickable. */
  .hero-banner { display: block; width: 100%; height: auto; }
</style>
```

```{image} _static/protonica-banner-gradient-2x.png
:alt: Protonica — constant-pH molecular dynamics for OpenMM
:class: only-dark hero-banner
```

```{image} _static/protonica-banner-gradient-light-2x.png
:alt: Protonica — constant-pH molecular dynamics for OpenMM
:class: only-light hero-banner
```

**Protonica** performs constant-pH molecular dynamics on top of OpenMM. Rather than assigning fixed
protonation states, it treats protonation as a fluctuating thermodynamic degree of freedom within a
semi-grand canonical ensemble: blocks of ordinary structural dynamics are interleaved with
non-equilibrium candidate Monte Carlo (NCMC) titration sweeps that add or remove protons at the
titratable sites while the solution pH is held fixed. The sampling is carried out in explicit solvent,
so that the protonation state of each ionizable group evolves in response to the pH, to its intrinsic
pKa, and to the environment imposed by the surrounding solute structure and solvent.

```{note}
Protonica is an early version: names and defaults may still change from one release to the next until version 1.0.
```

## What it does

Titratable sites are identified automatically from the input structure. Aspartate and glutamate are
represented as carboxylates carrying syn/anti dummy-proton microstates, histidine as its two neutral
tautomers together with the doubly protonated form, and lysine, cysteine, and tyrosine as their
respective acid-base pairs; cysteines engaged in disulfide bonds and the side chains of residues at
chain ends are recognized and excluded from the titration. Each titration attempt is accepted or
rejected under a Monte Carlo criterion constructed from the experimental model-compound pKa, a reference
free energy $\Delta G_\text{ref}$ calibrated for the chosen force field and water model, and the
non-equilibrium work expended during the NCMC switch.

Two kinds of move are available: a single-site protonation change, and a proton-transfer move that
relocates a proton between two sites. Both are constructed to obey detailed balance without
introducing a bias from the number of representational microstates. Electrostatics are treated with
particle-mesh Ewald in explicit solvent, and the atoms allowed to relax during a switch may be
restricted to the solvent alone or extended to the entire non-titrating system. A simulation is
driven as in OpenMM: `step()` runs the molecular dynamics, `titrate()` makes one sweep of titration
attempts, and `run()` interleaves the two; the sampled protonation states are recorded in a
crash-safe log by a reporter.

## Quick links

- If you are new to Protonica, begin with {doc}`installation` and {doc}`quickstart`; if you know OpenMM,
  {doc}`guide/coming-from-openmm` lists what is different.
- For running a complete system or calibrating a force field, see the {doc}`guide/index`.
- To run on a cluster, the {doc}`supercomputers/index` pages record what each machine needs and the
  job scripts tested on it: {doc}`SQUID <supercomputers/squid>` and {doc}`Miyabi-G <supercomputers/miyabi-g>`.
- The {doc}`theory/index` describes the method: the acceptance criterion, NCMC switching, and
  $\Delta G_\text{ref}$ calibration.
- The {doc}`api/index`, generated from the source, documents the classes and functions that a script uses, by
  task.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
```

```{toctree}
:hidden:
:caption: User guide

guide/index
```

```{toctree}
:hidden:
:caption: Supercomputers

supercomputers/index
```

```{toctree}
:hidden:
:caption: Theory

theory/index
```

```{toctree}
:hidden:
:caption: Reference

api/index
internals/index
```
