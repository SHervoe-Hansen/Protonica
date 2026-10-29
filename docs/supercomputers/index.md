# Supercomputers

```{warning}
Protonica is under active development. None of the API calls are final.
```

Protonica itself runs wherever OpenMM does. pH replica exchange adds MPI and one GPU per replica, and
that is where machines differ: how whole nodes are allocated, which MPI the job is launched with and
which one `mpi4py` was built against, how a rank finds its own GPU, and what the launch line must look
like for the ranks to spread over the nodes. A wrong answer to any of these does not produce an error;
it produces a run that is eight times slower than it should be, or one in which every replica sits at
the same pH.

The pages in this section record, for each machine the group uses, what it took to make a run behave,
with the job scripts that were tested on it. They are meant to be copied: take the scripts, change the
group, the number of nodes and the driver's pH ladder, and submit the test job before the production
one.

```{toctree}
:maxdepth: 1

squid
```

## Adding a machine

A page for a new machine answers, in this order, the questions whose wrong answers cost the most time:

1. how the scheduler hands out GPUs (whole nodes or single GPUs), and which queue is for short tests;
2. how to build the environment, in particular against which MPI `mpi4py` is compiled, and how the job
   is made to launch with that same MPI;
3. how each rank is pinned to its own GPU (`DeviceIndex` from the node-local rank, or a
   `CUDA_VISIBLE_DEVICES` the launcher sets), and the check that stops the run when the count is off;
4. the launch line that spreads the ranks over the nodes, verified on at least two nodes, since one
   node cannot tell a right launch line from a wrong one;
5. a test job of a few minutes whose output proves the placement, and the production job script;
6. the speed to expect per replica, so that a slow run is recognized as one.

The {doc}`squid` page is the template.
