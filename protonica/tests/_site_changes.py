"""Sites with modifications, for tests.

A protonation state cannot be changed, so the site gets new states in place of the old ones."""
from dataclasses import replace


def changeStates(site, **changes):
    """Change every state of a site.

    Each keyword is a field. Its value is the new value of the field, or a function of the state
    number that returns it."""
    site.protonationStates = [replace(state, **{name: value(number) if callable(value) else value for name, value in changes.items()})
                              for number, state in enumerate(site.protonationStates)]


def changeAtoms(site, change):
    """Replace every atom by ``change(state, place, atom)``.

    ``state`` is the number of its state and ``place`` its position in the state."""
    site.protonationStates = [replace(one, atoms=[change(state, place, atom) for place, atom in enumerate(one.atoms)])
                              for state, one in enumerate(site.protonationStates)]


def setIndex(site, state, place, index):
    """Set a different index for one atom of one state."""
    changeAtoms(site, lambda s, p, atom: replace(atom, index=index) if (s, p) == (state, place) else atom)
