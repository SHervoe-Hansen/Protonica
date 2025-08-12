"""
protonation.py: Management of titratable residues and protonation-state logic.

This software is part of the [project name] project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: Osaka University
Funding: [Include funding source here]

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Stefan Hervø-Hansen"

import random

class ProtonationManager:
    """
    Manages titratable sites and their protonation states.
    """

    def __init__(self):
        self.titratable_sites = titratable_sites
        self.current_states = [site.initial_state for site in titratable_sites]

    def get_current_state(self):
        """
        Returns the current protonation state of the system
        """
        return list(self.current_states)
    
    def propose_new_state(self, current_state):
        """
        Proposes a new protonation state by toggling a randomly selected site.
        """
        new_state = list(current_state)
        i = random.randint(0, len(new_state)-1)
        site = self.titratable_sites[i]
        new_state[i] = site.get_alternative_sate(current_state[i])
        return new_state
    
    def apply_state(self, state):
        """
        Applies a given protonation state to the system (undo)
        """
        self.current_states = list(state)
        # TODO: Update OpenMM system with updated changes and possibly VdW


class TitrationSite:
    def __init__(self, residue_index, states, initial_state=0):
        self.residue_index = residue.index
        self.states = states         # e.g., list of dicts with charge/params?
        self.initial_state = initial_state

    def get_alterantive_state(self, current):
        return (current + 1) % len(self.states)