"""Sites with something changed, for tests. A protonation state cannot be changed, so the site is given others in its place."""
from dataclasses import replace


def changeStates(site, **changes):
    """Change every state of a site: each keyword is a field, and its value what the field becomes, or a function of the state's number."""
    site.protonationStates = [replace(state, **{name: value(number) if callable(value) else value for name, value in changes.items()})
                              for number, state in enumerate(site.protonationStates)]


def changeAtoms(site, change):
    """Make of every atom what ``change(state, place, atom)`` gives, with the number of its state and its place in it."""
    site.protonationStates = [replace(one, atoms=[change(state, place, atom) for place, atom in enumerate(one.atoms)])
                              for state, one in enumerate(site.protonationStates)]


def setIndex(site, state, place, index):
    """Give one atom of one state another index."""
    changeAtoms(site, lambda s, p, atom: replace(atom, index=index) if (s, p) == (state, place) else atom)
