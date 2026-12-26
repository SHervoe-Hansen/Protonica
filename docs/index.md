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

**Protonica** runs constant-pH molecular dynamics with OpenMM. An ordinary simulation keeps every acid and base in the
protonation state that it was given at the start. Protonica is given the pH instead, as a thermostat is given the
temperature. The residues then bind and release their protons along the run, in explicit solvent, as often as that pH and
their surroundings make them. {doc}`concepts` explains the method on one page.

```{note}
Protonica is an early version: names and defaults may still change from one release to the next until version 1.0.
```

## What it does

- **It titrates proteins.** Aspartate, glutamate, histidine, cysteine, lysine and tyrosine are found in the structure,
  each with all its tautomers and places for a proton. With ff19SB the chain ends titrate as well.
- **It gives titration curves and pKa**, with their errors, from runs at several pH values.
- **It works in explicit solvent.** Each change of state is a short nonequilibrium switch in which the protein and the
  water follow the new charges, and it is accepted or refused so that detailed balance holds.
- **It is calibrated** for two force fields, amber10 in TIP3P water and ff19SB in OPC. The reference energies for another
  one are calculated with the same package.
- **It couples the pH values** by replica exchange, with a GPU for each, and sorts the trajectories by pH.
- **It is used as OpenMM is.** A script is an OpenMM script. `step()` runs dynamics, `run()` runs dynamics and
  titration, and reporters and checkpoints work as they do there.

## Quick links

- If you are new to Protonica, begin with {doc}`installation` and {doc}`quickstart`. If you are new to constant-pH MD,
  read {doc}`concepts`; if you know OpenMM, {doc}`guide/coming-from-openmm` lists what is different.
- For running a complete system or calibrating a force field, see the {doc}`guide/index`.
- To run on a cluster, the {doc}`supercomputers/index` pages record what each machine needs and the
  job scripts tested on it: {doc}`SQUID <supercomputers/squid>` and {doc}`Miyabi-G <supercomputers/miyabi-g>`.
- The {doc}`theory/index` describes the method: the acceptance criterion, NCMC switching, and
  $\Delta G_\text{ref}$ calibration.
- The {doc}`api/index`, generated from the source, documents the classes and functions that a script uses, by
  task.
- {doc}`changelog` lists what is new in each version and what is not there yet. For questions and problems see {doc}`contributing`.
- To cite Protonica, see the file [`CITATION`](https://github.com/SHervoe-Hansen/Protonica/blob/main/CITATION).

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
concepts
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

```{toctree}
:hidden:
:caption: About

changelog
contributing
```
