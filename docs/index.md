# Protonica

```{raw} html
<style>
  /* The banner below is the wordmark hero, so hide this page's redundant text title.
     It stays in the DOM for the browser tab, footer nav, and screen readers. */
  h1:first-of-type {
    position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0;
    border: 0; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap;
  }
  /* The size of the banner is set in CSS and not with the :width: option. docutils would wrap a
     scaled image in a link that opens it, and this banner is only decoration. */
  .hero-banner { display: block; width: 100%; height: auto; }
</style>
```

```{image} _static/protonica-banner-gradient-2x.png
:alt: Protonica, constant-pH molecular dynamics for OpenMM
:class: only-dark hero-banner
```

```{image} _static/protonica-banner-gradient-light-2x.png
:alt: Protonica, constant-pH molecular dynamics for OpenMM
:class: only-light hero-banner
```

**Protonica** runs constant-pH molecular dynamics with OpenMM. In an ordinary simulation, every acid and base
keeps the protonation state that it was given at the start. In Protonica you set the pH, as you would set the
temperature of a thermostat. The residues then bind and release their protons during the run, in explicit
solvent. How often they do this depends on the pH and on their surroundings. {doc}`concepts` explains the method
on one page.

```{note}
Protonica is an early version. Until version 1.0, names and defaults may still change from one release to the
next.
```

## What it does

- **It titrates proteins.** Protonica finds the aspartates, glutamates, histidines, cysteines, lysines and
  tyrosines in the structure, with all their tautomers and all places for a proton. With ff19SB the chain ends
  titrate as well.
- **It gives titration curves and pKa values** with their errors, from runs at several pH values.
- **It works in explicit solvent.** Each change of state is a short nonequilibrium switch, in which the protein
  and the water follow the new charges. The change is accepted or rejected so that detailed balance holds.
- **It is calibrated** for two force fields, amber10 in TIP3P water and ff19SB in OPC water. You can calculate
  the reference energies for another force field with the same package.
- **It couples the pH values** by replica exchange, with a GPU for each of them, and sorts the trajectories by
  pH.
- **You use it like OpenMM.** A Protonica script is an OpenMM script. `step()` runs dynamics, and `run()` runs
  dynamics and titration. Reporters and checkpoints work as they do in OpenMM.

## Quick links

- If you are new to Protonica, begin with {doc}`installation` and {doc}`quickstart`. If you are new to
  constant-pH MD, read {doc}`concepts`. If you know OpenMM, {doc}`guide/coming-from-openmm` lists what is
  different.
- The {doc}`guide/index` explains how to run a complete system and how to calibrate a force field.
- If you want to run on a cluster, the {doc}`supercomputers/index` pages describe what each machine needs. They
  have job scripts that were tested on {doc}`SQUID <supercomputers/squid>` and
  {doc}`Miyabi-G <supercomputers/miyabi-g>`.
- The {doc}`theory/index` describes the method, with the acceptance criterion, NCMC switching, and the
  calibration of $\Delta G_\text{ref}$.
- The {doc}`api/index` documents the classes and functions that a script uses, ordered by task. It is generated
  from the source.
- The {doc}`changelog` lists what is new in each version and what is still missing. For questions and problems,
  see {doc}`contributing`.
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
