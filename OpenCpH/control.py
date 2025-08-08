"""
control.py: OpenMM NCMC engine for doing titrations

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

import logging

class CpHMD:
    '''
    CpHMD controller class for OpenMM with NCMC titration
    
    This class coordinates the MD and NCMC steps during a constant-pH simulation
    '''

    def __init__(self):
        self.simulation = simulation
        self.protonation_manager = protonation_manager
        self.ncmc_engine = ncmc_engine
        self.logger = logger or logging.getLogger(__name__)
        self.accepted_moves = 0
        self.total_moves = 0

    def run(self, n_iterations, n_md_steps):
        '''
         Runs the CpHMD loop: alternating MD steps and NCMC protonation attempts.
        '''

        for i in range(n_iterations):
            self.logger.info(f"Iterations {i+1}/{n_iterations}: Running MD for {n_md_steps} steps.")
            self.simulation.step(n_md_steps)
            self.attempt_ncmc_move()

    def 