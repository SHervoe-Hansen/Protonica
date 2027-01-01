"""
Draw the figure of the guide that shows the offset of a protein's box.

The figure is docs/_static/box-offset.png. Its numbers come from simulations of lysozyme in truncated
octahedra with 0.8 to 3.5 nm of padding, in amber10 with TIP3P and in ff19SB with OPC. The protein was
held in its shape. The potential comes from 50 ns for each box, and each free energy of a
deprotonation from 24 windows with 150 ns in total. Run the script with::

    PYTHONPATH=. python tools/docs_box_offset.py
"""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from protonica import ReferenceEnergies
from protonica.referenceenergies import WATER_POTENTIALS

STATIC = Path(__file__).resolve().parent.parent / "docs" / "_static"
RT_LN10 = 5.7080                                            # kJ/mol for one pH unit at 298.15 K

# The mean potential in TIP3P (kJ/mol for a unit charge) by the distance from the nearest heavy atom
# of the protein (nm), in steps of 0.05 nm from 0.125 nm on, by the padding of the box.
PROFILE = {
    1.0: (69.2, 58.6, 37.8, 4.8, -9.3, -10.9, -9.3, -8.0, -7.7, -8.3, -8.9, -9.1, -9.1, -9.1, -9.2, -9.3,
         -9.4, -9.6, -9.6, -9.7, -9.7, -9.7, -9.8, -9.8, -9.8, -9.8, -9.8, -9.9, -9.7, -9.7,
         -9.6, -9.4, -9.5),
    3.5: (74.2, 63.6, 43.2, 10.3, -3.5, -5.2, -3.6, -2.1, -1.8, -2.2, -2.7, -2.9, -2.8, -2.6, -2.6, -2.6,
         -2.7, -2.8, -2.8, -2.8, -2.8, -2.8, -2.9, -2.9, -2.9, -2.9, -3.0, -3.0, -3.1, -3.2,
         -3.2, -3.3, -3.3, -3.3, -3.3, -3.4, -3.4, -3.4, -3.3, -3.3, -3.2, -3.2, -3.2, -3.2,
         -3.2, -3.1, -3.1, -3.1, -3.1, -3.1, -3.1, -3.1, -3.1, -3.2, -3.2, -3.2, -3.2),
}

# For each box: the padding (nm), the volume (nm^3), the number of water molecules per nm^3 in the
# whole box and in the water far from the protein, and the mean potential of this water with its error.
BOXES = {
    "tip3p": ((0.8, 138.5, 28.928, 32.947, -10.36, 0.09), (1.0, 155.0, 29.363, 32.947, -9.37, 0.12), (1.5, 199.5, 30.155, 32.941, -7.28, 0.11),
              (2.5, 312.8, 31.156, 32.933, -4.78, 0.06), (3.5, 463.6, 31.730, 32.932, -3.17, 0.07)),
    "opc": ((0.8, 137.8, 29.123, 33.262, -11.26, 0.12), (1.0, 154.1, 29.572, 33.265, -10.06, 0.12), (1.5, 200.1, 30.415, 33.267, -7.63, 0.12),
            (2.5, 310.4, 31.425, 33.265, -5.07, 0.11), (3.5, 459.6, 32.024, 33.265, -3.36, 0.09)),
}
# The free energy of the deprotonation of Asp 101 and His 15 (proton HE2) in the same boxes, in kJ/mol.
# The estimator gives errors of 0.08 to 0.15 for these values. Their scatter about the lines is 0.1 to 0.3.
ENERGIES = {
    "tip3p": {"Asp 101": (-145.65, -146.50, -148.64, -151.88, -153.01), "His 15": (-75.97, -77.21, -79.37, -82.61, -84.19)},
    "opc": {"Asp 101": (-89.89, -91.03, -93.05, -96.00, -97.43), "His 15": (-80.43, -82.03, -83.71, -86.88, -88.39)},
}
TABLES = {"tip3p": "amber10_tip3p/charge_accumulation.json", "opc": "ff19sb_opc/charge_accumulation.json"}

NAVY, BLUE, LIGHT_BLUE, ORANGE = "#123f75", "#257de0", "#4a90e6", "#d9730d"
INK, GRAY, FAINT = "#191919", "#666666", "#dcdcdc"


def offsets(water, paddings=None):
    """Return the offset by the formula and the one that follows from the mean potential of the water,
    in pH units.

    Both are relative to the boxes of the calibration, which contain almost only water. The potential
    of the water in these boxes is calculated with the formula. If ``paddings`` are given, return
    only the offset by the formula, for boxes with these paddings (nm)."""
    perWater, calibration = WATER_POTENTIALS[water], ReferenceEnergies.load(TABLES[water]).waterDensity
    padding, volume, n, bulk, found, _ = np.array(BOXES[water]).T
    if paddings is not None:
        # The width of a box grows in proportion to the padding, and the protein takes the place of
        # the same number of water molecules in every box.
        width = np.polynomial.Polynomial.fit(padding, np.cbrt(volume), 1)
        n = bulk.mean() - np.mean((bulk - n) * volume) / width(paddings)**3
        return perWater * (calibration - n) / RT_LN10
    return perWater * (calibration - n) / RT_LN10, (-found - perWater * (bulk - calibration)) / RT_LN10


def offsetsFromEnergies(water, site):
    """Return the offset that follows from the free energies of a site, in pH units, and the slope of
    the free energies against 1/V in kJ/mol nm^3.

    The free energy in an infinite box is the end of the line through the free energies. The offset is
    relative to the boxes of the calibration, as in :func:`offsets`."""
    _, volume, _, bulk, _, _ = np.array(BOXES[water]).T
    energies = np.array(ENERGIES[water][site])
    slope, infinite = np.polyfit(1.0 / volume, energies, 1)
    calibration = WATER_POTENTIALS[water] * (bulk.mean() - ReferenceEnergies.load(TABLES[water]).waterDensity)
    return (energies - infinite - calibration) / RT_LN10, slope


def draw():
    figure = Figure(figsize=(7.4, 3.3), layout="constrained")
    left, right = figure.subplots(1, 2)

    left.axvspan(0.0, 0.28, color="#f0efec", linewidth=0)
    left.text(0.14, -14.0, "protein", rotation=90, ha="center", va="bottom", fontsize=8, color=GRAY)
    left.text(0.36, 9.2, "up to +80 inside the protein", ha="left", va="top", fontsize=8, color=GRAY)
    left.axhline(0.0, color=GRAY, linewidth=1.0)
    left.text(2.98, 0.4, "mean over each box", ha="right", va="bottom", fontsize=8, color=GRAY)
    for (padding, values), color in zip(PROFILE.items(), (NAVY, LIGHT_BLUE)):
        distance = 0.125 + 0.05 * np.arange(len(values))
        left.plot(distance, values, color=color, linewidth=1.8, solid_capstyle="round")
        # the mean potential of the water that is more than 1 nm away from the protein
        far = next(box[4] for box in BOXES["tip3p"] if box[0] == padding)
        left.annotate(f"{padding:g} nm of padding: {far:.1f}".replace("-", "−"), (1.05, far), xytext=(0, -13 if padding == 1.0 else 9),
                      textcoords="offset points", fontsize=8, color=INK)
    left.set(xlim=(0.0, 3.0), ylim=(-15.0, 10.0))
    left.set_xlabel("distance from the protein (nm)", fontsize=8, color=INK)
    left.set_ylabel("mean potential (kJ/mol for a unit charge)", fontsize=8, color=INK)
    left.set_title("The potential around lysozyme", loc="left", fontsize=9, fontweight="bold", color=INK)
    left.set_title("in TIP3P", loc="right", fontsize=8, color=GRAY)

    right.axhline(0.0, color=GRAY, linewidth=1.0)
    for water, color, name in (("tip3p", BLUE, "amber10 in TIP3P"), ("opc", ORANGE, "ff19SB in OPC")):
        line = np.linspace(0.75, 3.6, 200)
        right.plot(line, offsets(water, line), color=color, linewidth=1.8)
        right.plot([], [], "s", markersize=7.5, color=color, label=name)
        for site, marker, aside in (("Asp 101", "o", -0.045), ("His 15", "^", 0.045)):         # side by side, because the values are nearly the same
            right.plot([box[0] + aside for box in BOXES[water]], offsetsFromEnergies(water, site)[0], marker, markersize=7.5, color=color,
                       markeredgecolor="white", markeredgewidth=0.9)
    right.text(0.66, 0.03, "with a co-ion, it should be zero", ha="left", va="bottom", fontsize=8, color=GRAY)
    right.set(xlim=(0.6, 3.7), ylim=(-0.12, 2.0), yticks=(0.0, 0.5, 1.0, 1.5, 2.0))
    right.set_xlabel("padding (nm)", fontsize=8, color=INK)
    right.set_ylabel("all pKa values are too high by", fontsize=8, color=INK)
    right.set_title("The offset of the pKa values", loc="left", fontsize=9, fontweight="bold", color=INK)
    right.plot([], [], "o", markersize=7.5, color=GRAY, markeredgecolor="white", markeredgewidth=0.9, label="measured for Asp 101")
    right.plot([], [], "^", markersize=7.5, color=GRAY, markeredgecolor="white", markeredgewidth=0.9, label="measured for His 15")
    right.plot([], [], color=GRAY, linewidth=1.8, label="formula")
    right.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8, labelcolor=INK, handletextpad=0.5, handlelength=1.4, borderaxespad=0.3)

    for panel in (left, right):
        panel.grid(color=FAINT, linewidth=0.8)
        panel.set_axisbelow(True)
        panel.spines[["top", "right"]].set_visible(False)
        panel.spines[["left", "bottom"]].set_color(GRAY)
        panel.tick_params(labelsize=8, length=3, color=GRAY, labelcolor=INK)
    return figure


if __name__ == "__main__":
    for water, boxes in BOXES.items():
        found = {site: offsetsFromEnergies(water, site) for site in ENERGIES[water]}
        for k, (box, formula, potential) in enumerate(zip(boxes, *offsets(water))):
            print(f"{water}, {box[0]:g} nm of padding: formula {formula:.2f}, potential {potential:.2f}, "
                  + ", ".join(f"{site} {offset[k]:.2f}" for site, (offset, _) in found.items()))
        print(f"{water}: slope against 1/V " + ", ".join(f"{site} {slope:.0f}" for site, (_, slope) in found.items()) + " kJ/mol nm^3")
    draw().savefig(STATIC / "box-offset.png", dpi=150, facecolor="white")
