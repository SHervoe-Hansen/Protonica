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
one. Every page has the same three sections, so that a reader who knows one machine's page finds their
way on the next:

1. **Installation**: building the environment on that machine, in particular `mpi4py` compiled
   against the site's MPI and an OpenMM build the nodes' driver supports, with the one-line checks
   that prove each.
2. **Running with the queueing system**: the scheduler and its directives, how each rank is pinned to
   its own GPU, the launch line that spreads the ranks over the nodes, a test job of a few minutes
   whose output proves the placement, and the production job script.
3. **Good to know**: the queues and their limits, where the output goes, the speed to expect per
   replica, and the symptoms of the mistakes made so far, each with its cause.

```{toctree}
:maxdepth: 1

squid
miyabi-g
```

## Writing a page for a new machine

Copy the skeleton below to `docs/supercomputers/<machine>.md`, add the file to the list above, and
fill it in the way the {doc}`squid` page does. Keep the three headings; add subsections under them as
needed. Put in the scripts that ran, not scripts that should work, and say when they were checked,
since modules and queues change. The launch line deserves a test on at least two nodes, because one
node cannot tell a right launch line from a wrong one.

```markdown
# <Machine> (<institution>)

One paragraph: what the machine is, how its GPUs are handed out, when this page was
checked, and a link to the site's own documentation.

## Installation

The commands that build the environment on this machine, ending with the two checks:
`mpi4py` reports the MPI the jobs launch with, and OpenMM lists the CUDA platform.

## Running with the queueing system

The scheduler's commands and directives; how each rank takes its own GPU; the launch
line and why it is written that way; the test job script and what its output must
show; the production job script.

## Good to know

Queues and limits; where the output files go; the speed to expect per replica; the
symptoms of each mistake made so far, and its cause.
```
