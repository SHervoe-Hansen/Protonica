# Supercomputers

Protonica itself runs wherever OpenMM does. A pH replica exchange also needs MPI and one GPU per replica, and
this is where machines differ:

- how whole nodes are allocated
- which MPI launches the job, and which one `mpi4py` was built against
- how a rank finds its own GPU
- how the launch line must look so that the ranks are spread over the nodes

A mistake in one of these points does not always cause an error. The run may be eight times slower than it
should be, or every replica may have the same pH. The driver of the example stops if it can detect such a
mistake.

The pages in this section describe what was needed to get a run working on each machine that the developers use.
They contain the job scripts that were tested there, and you are welcome to copy them. Enter your own group,
adapt the number of nodes and the pH ladder of the driver, and submit the test job before the production job.
All pages have the same three sections, so if you know the page of one machine, you will find your way on the
next:

1. **Installation** explains how to build the environment on this machine. The important parts are an `mpi4py`
   that is compiled against the MPI of the site, and an OpenMM build that the driver of the nodes supports. A
   one-line check for each of them shows that it is right.
2. **Running with the queueing system** covers the scheduler and its directives, how each rank gets its own GPU,
   and the launch line that spreads the ranks over the nodes. It also has a test job of a few minutes, whose
   output proves the placement, and the job script for production.
3. **Good to know** covers the queues and their limits, the location of the output files and the expected speed
   per replica. It also lists the symptoms of the mistakes that were made so far, each with its cause.

```{toctree}
:maxdepth: 1

squid
miyabi-g
```

## Writing a page for a new machine

Copy the template below to `docs/supercomputers/<machine>.md`, add the file to the list above, and fill it in.
The {doc}`squid` page is a good example. Keep the three headings and add subsections under them as needed. Use
the scripts that you have run, and not scripts that should work. Say when you checked them, because modules and
queues change. Test the launch line on at least two nodes, because a single node cannot show whether a launch
line is right or wrong.

```markdown
# <Machine> (<institution>)

One paragraph that describes the machine and how its GPUs are assigned to jobs, with the
date of the last check of this page and a link to the documentation of the site.

## Installation

The commands that build the environment on this machine. At the end, check two things:
`mpi4py` reports the MPI library that the jobs use, and OpenMM lists the CUDA platform.

## Running with the queueing system

- the commands and directives of the scheduler
- how each rank gets its own GPU
- the launch line, and why it is written in this way
- the script of a test job, and what its output must show
- the script of a production job

## Good to know

- queues and limits
- where the output files are written
- the expected speed per replica
- known mistakes, with their symptoms and causes
```
