"""
ncmc.py: NCMC switching engine for protonation-state transitions in CpHMD.

This software is part of the pyERmod project, which provides a Python-based
implementation of the ERmod analysis for molecular simulations.

Original ERmod (Fortran version) developed by: Nobuyuki Matubayasi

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


class NCMCEngine:
    """
    Handles NCMC switching protocol for the CpHMD protonation state changes
    """
    def __init__(self, integrator, nsteps):
        self.integrator = integrator
        self.nsteps = nsteps

    def perform_ncmc_switch(self, context, state_a, state_b):
        """
        """

        # TODO: implement parameter interpolation over self.nsteps
        # Current: Mock calculation

        # === MOCK WORK CALCULATION ===
        import random
        work = random.uniform(-5, 5)

        # Metropolis criterion
        import math
        if work < 0 or random.random() < math.exp(-work):
            return work, True
        else:
            return work, False