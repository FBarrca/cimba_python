.. _tut_1:

1. Build and run your first model
=================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** How long is the line, and can we trust the answer?

   **You will learn to**

   * describe a system as a model with processes, queues and random inputs
   * run it many times and read the average with its uncertainty
   * replace invented randomness with recorded data

   **Builds on** a little Python. No simulation experience needed.

   **Try it.** :download:`queue.ipynb <../../tutorial/queue.ipynb>` · :doc:`Setup <notebooks>`

A shop has one clerk. Every minute 0.75 customers come in on average, and serving one takes a
minute on average. So the clerk is free a quarter of the time. How many customers are waiting?

It's tempting to say *none*: there is more time than work. The real answer is 2.25. This
chapter shows where that number comes from, and how to find it when no formula exists.

We build one small model from scratch and then let it grow. We watch it run, measure it
properly, turn it into a reusable part, and test 39 different levels of business on all CPU
cores. At the end we swap the invented randomness for recorded data.

Mathematicians call our shop the **M/M/1 queue**. The two Ms say that the time between
customers and the time to serve one are both random, with many short times and a few long
ones (an *exponential* distribution). The 1 is the single clerk. It is about the
best-understood system in queueing theory, and that is why we start here. If our
simulation disagrees with the formula, the bug is ours.

The formula gives the average number of customers *waiting*, not counting the one being
served:

.. math::

   L_q = \frac{\rho^2}{1 - \rho}

where :math:`\rho` is the **utilization**, the share of the time that the clerk is busy. You
get it by dividing the arrival rate by the service rate. Here that is 0.75 / 1.0 = 0.75, so
:math:`L_q = 2.25`.

Why is there a queue at all, when the clerk is free a quarter of the time?
Because arrivals bunch up. If four customers come at once, three must wait. If
nobody comes for a while, the server can't use that time to work ahead. **Idle time
is lost, but busy time leaves a queue.** The less spare time there is, the longer a
queue takes to clear:

.. list-table::
   :header-rows: 1
   :widths: 50 50
   :class: input-choices

   * - Utilization
     - Customers waiting, on average
   * - 50%
     - 0.5
   * - 75%
     - 2.25
   * - 90%
     - 8.1
   * - 95%
     - 18.05

From 90% to 95% the server works only a little more, and the queue more than doubles.
With gaps and services that never vary, there would be no queue in any of these
rows. If you plan with averages only, you don't see it coming.

Arrival, service and the queue
------------------------------

Think about what the system *is* before thinking about code. There is:

* an **arrival process** that, again and again, waits a random time and then
  adds a customer to the line;
* a **service process** that, again and again, takes a customer from the line
  (waiting if there is none) and spends a random time serving them;
* the **line** itself. We don't care who the customers are, only how many are
  waiting, so a simple counter is enough.

In PyCimba, each of those becomes one line or one method of a
:class:`cimba.Model` subclass:

.. literalinclude:: ../../tutorial/tut_1_1.py
   :pyobject: MM1
   :caption: tutorial/tut_1_1.py
   :linenos:

Before reading it line by line, here is the model as
:func:`cimba.diagrams.process_graph` draws it straight from this code:
inputs feed processes, the arrival process puts into the queue, and the
service process gets from it.

.. cimba-diagram:: tutorial.tut_1_1:MM1
   :direction: LR

Let's go through it.

**Inputs** (lines 2–3). ``interarrival`` and ``service_time`` are the two
sources of randomness in the system. Declaring them as
``cb.Input[float]`` says "this model consumes a sequence of floats". The value
after ``=`` is the *default source*: exponential distributions with means
1/0.75 and 1.0. We'll see later why keeping *what* the model consumes separate
from *how* it is produced is so useful.

**An entity** (line 4). ``queue: cb.Container`` declares a native simulation
entity: a counted level that processes can ``put`` into and ``get`` from. A
``get`` on an empty container *blocks* until something arrives. The container
also keeps time-weighted statistics about its level.

**An output** (line 5). ``avg_queue_length: cb.Output[float]`` is a number the
trial reports when it finishes. A **trial** is one complete run of the model, from start
to end, with its own random numbers. Each trial gets its own copy.

**Processes** (lines 7–17). Methods decorated with ``@cb.process`` run as
simulated processes. They start when the trial starts and run concurrently in
simulated time. Read ``arrival`` aloud: *forever: wait for the next gap, then
put one customer in the queue.* ``service`` reads just as naturally.

The interesting lines are the blocking calls. ``cb.hold(t)`` suspends the
process for ``t`` units of simulated time. ``self.queue.get(1)`` suspends it
until the queue has a customer to hand over. While one process is suspended,
the engine runs whichever event is next in time, maybe the other process
waking up. When a process resumes, it continues on the very next line, with
all its local variables intact. There is no ``yield``, no callback chain and
no state machine. PyCimba processes are *stackful coroutines*: each one keeps its
own place in the code while it waits. So a blocking call can happen anywhere, even
deep inside a helper function.

**A hook** (lines 19–21). ``@cb.on_end`` marks a method that runs once after
the simulation stops. Here it reads the container's time-weighted mean level
into our output.

.. admonition:: What is ``self`` inside a process?
   :class: note

   Process and hook methods are compiled to machine code with Numba. Inside
   them, ``self`` is not the Python object you created. It is a typed *view*
   of this trial's private copy of the model's data. ``self.queue`` is the
   trial's native container, and ``self.interarrival`` is the trial's input
   handle. That is why every trial can run on its own core without sharing
   anything. The rules for compiled code are collected in
   :doc:`../concepts/compiled_code`.

Running an experiment
---------------------

A model class only describes the system. To simulate it we create an instance
and hand it to an :class:`~cimba.Experiment`:

.. literalinclude:: ../../tutorial/tut_1_1.py
   :pyobject: main
   :linenos:

``cb.Window(duration=10.0)`` tells the trial to simulate ten time units.
``seed=42`` makes the run reproducible: the same seed gives exactly the same
random numbers, on any machine and with any number of worker threads.

``run()`` compiles the model class (the first time only), runs the trial on
the native engine and returns a :class:`~cimba.Results`. We read the output
back **through the model object**: ``results[model].avg_queue_length``. That
is an array shaped ``(design points, replications)``. A **design point** is one setup to
try, and a **replication** is one more run of the same setup with other random numbers. We
have one of each, so ``[0, 0]`` picks our only trial.

.. code-block:: console

   $ uv run python tutorial/tut_1_1.py
   Average queue length over the first 10 time units: 0.301895

That's nowhere near 2.25, and it shouldn't be. Ten time units is a handful of
customers, and the queue started empty. But it proves the pieces are
connected. Next, let's see what's going on inside.

How a trial runs, and how it stops
----------------------------------

Both processes loop forever, so what stops the simulation? The
**measurement window** does. Every trial follows the same timeline:

.. raw:: html
   :file: ../static/diagrams/timeline.svg.html

1. Entities are created and every ``@cb.on_start`` hook runs.
2. All ``@cb.process`` methods start at time 0.
3. At ``warmup``, entity statistics are reset and recording begins.
4. At ``warmup + duration``, recording stops.
5. At ``warmup + duration + cooldown``, the model's processes are stopped.
6. Once no events remain, every ``@cb.on_end`` hook runs, and outputs are
   read.

``cb.Window(warmup=100, duration=5_000)`` is the usual choice for a
steady-state question, such as "how long is the queue on a normal day?". The model
starts empty, which isn't normal. The warmup lets the queue fill up to its usual level
before we start to measure.

Some systems have a natural end instead: a day's orders, a batch of jobs. For
those, use ``cb.Window.until_idle()`` (also the default if you pass no
window). The trial runs until the event queue is empty, recording from time 0.
And when the *model* decides it's done, for example after the 1,000th
customer, a process can call ``cb.end_trial()``. The event loop stops
immediately, the ``on_end`` hooks still run, and the trial counts as a
success.

Watching it run: logging
------------------------

When a model is small, the fastest way to trust it is to watch it. Compiled
processes can write to the engine's logger with :func:`cimba.log`, which
takes a flag, a **literal** message string and an optional number:

.. literalinclude:: ../../tutorial/tut_1_3.py
   :pyobject: MM1.arrival

User messages are filtered by a bitmask, so you can leave ``cb.log`` calls in
your model and switch categories on only when you need them:

.. literalinclude:: ../../tutorial/tut_1_3.py
   :pyobject: main

.. code-block:: console

   $ uv run python tutorial/tut_1_3.py
   0     0.85030  arrival  python (0):  Puts one into the queue
   0     0.85030  arrival  python (0):  Holds for 0.497785
   0      1.0076  service  python (0):  Gets one from the queue
   0      1.0076  service  python (0):  Got one, services it for 0.283735
   0      1.2913  service  python (0):  Gets one from the queue
   0      1.3481  arrival  python (0):  Puts one into the queue
   ...

Each line shows the trial index, the simulated time, the process name and our
message. The trace reads like a story. At t = 1.2913 the server asks for a
customer, finds none and blocks. At 1.3481 the arrival puts one in, and in the
same instant the server wakes up and starts serving. That is the blocking
semantics working exactly as described.

.. tip::

   Log output from parallel trials interleaves. Use ``run(workers=1)`` and a
   short window while debugging, and turn logging off
   (``cb.set_engine_log_level(0)``) before large runs.

Collecting statistics
---------------------

Now let's measure properly. We need two things: a long run, so the average
settles, and a warmup, so the empty start doesn't bias it.

.. literalinclude:: ../../tutorial/tut_1_4.py
   :pyobject: main

.. code-block:: console

   $ uv run python tutorial/tut_1_4.py
   Average queue length: 2.119869

Closer to 2.25. The remaining gap is noise from a single run, which we'll deal
with shortly by running many replications.

Datasets and captured histories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``mean_level()`` is a *time-weighted* statistic: it answers "on average over
time, how long was the queue?" If the queue is empty for eight minutes and holds five
customers for two, the time-weighted mean is 5 × 2 / 10 = 1, not the 2.5 halfway
between 0 and 5. Sometimes you want plain samples instead, such
as one value per customer. That's what a :class:`~cimba.Dataset` is for:

.. literalinclude:: ../../tutorial/tut_1_2.py
   :pyobject: MM1
   :emphasize-lines: 5, 14, 26

``record(value)`` adds a sample; ``sample_mean()``, ``sample_count()`` and
``sample_max()`` summarize them inside the trial. Datasets are cleared when the
measurement window opens, so warm-up samples never pollute your statistics.
Without a warmup the window opens as the processes start, so samples they
record at time 0 count, but samples recorded in ``@cb.on_start`` hooks do not.

Summaries are often enough. When you want the full picture, a histogram or a
plot of the queue over time, ask PyCimba to **capture** the entity:

.. literalinclude:: ../../tutorial/tut_1_2.py
   :pyobject: main
   :emphasize-lines: 3-4, 8

An entity declared without a value, like ``queue: cb.Container``, is created
for you when the experiment is set up. To *configure* one, create it yourself
and assign it (line 3). Then ``capture()`` is set on that entity **object**
before the run. Afterwards
``results[model].queue`` is a :class:`~cimba.Signal`, and
``.trial(point, replication)`` returns read-only ``(times, values)`` arrays.
A captured container gives you every change of its level. A captured dataset
gives you its samples (and an empty ``times`` array). Plotting the queue is
then ordinary matplotlib:

.. code-block:: python

   import matplotlib.pyplot as plt

   times, level = results[model].queue.trial(0, 0)
   plt.step(times, level, where="post")
   plt.xlabel("simulated time")
   plt.ylabel("customers waiting")

Captures keep every sample of every trial in memory, so enable them on the
entities you need to look at, not by default.

Packaging the queue as a component
----------------------------------

Real models have parts. Before our model grows, let's separate the *station*,
the queue with its arrivals and server, from the *study* that measures it.
Models can contain other models:

.. literalinclude:: ../../tutorial/tut_1_5.py
   :pyobject: MM1Station

.. literalinclude:: ../../tutorial/tut_1_5.py
   :pyobject: MM1

``station: MM1Station`` declares a **child model**. We create it in
``__init__`` like any Python attribute. Inside compiled code,
``self.station.queue`` reaches the child's container directly. A child can
have its own processes, hooks, inputs and children, to any depth.

Because the station is an object, we configure it as one. Here we set the
utilization by replacing the station's arrival source:

.. literalinclude:: ../../tutorial/tut_1_5.py
   :pyobject: run_mm1_trial
   :emphasize-lines: 4

.. note::

   ``__init__`` runs only in Python, when you *build* the model. It wires up
   the object graph and sets values. It is never compiled and never runs
   inside a trial. Constructing a model is cheap and has no side effects:
   nothing is compiled until ``run()``.

Sweeping utilization across all cores
-------------------------------------

One trial answers one question once. To validate the model we want the
average queue length at many utilizations, each with several independent
**replications**, so we can put a confidence interval on it. The interval says how
far our average may be from the true one because we ran only a limited number of
trials. More replications make it narrower. Trying many values is a **sweep**:

.. literalinclude:: ../../tutorial/tut_1_6.py
   :pyobject: sweep_rho
   :emphasize-lines: 6-8

``cb.sweep(*values)`` creates a **design axis**. You can assign a sweep to any
``Param`` field, or, as here, use it inside a source: ``axis.map(f)`` derives
a second sweep that moves in lockstep with the first. The experiment expands
every sweep into **design points** (39 here) and runs ``replications`` trials
at each: 390 trials, spread over all CPU cores.

Results keep that shape. ``results[model].avg_queue_length.values`` is a
``(39, 10)`` array, one row per design point, and ``results.levels(axis)``
tells you the swept value at each row. The command-line version prints
standard errors by default. With ``pycimba[stats]`` installed, pass
``--intervals`` for exact Student's t intervals.

.. code-block:: console

   $ uv run python tutorial/tut_1_7.py -n 10 -d 100000 -w 1000 -t --intervals
   Cimba engine 3.0.0
        rho  simulated     +/-95%     theory
      0.025     0.0006     0.0001     0.0006
      ...
      0.500     0.4980     0.0097     0.5000
      ...
      0.750     2.2335     0.0841     2.2500
      ...
      0.950    17.8149     2.2587    18.0500
      0.975    38.9006     7.3710    38.0250

   390 trials in 0.64 s

.. figure:: ../static/tut_1_6_python.svg
   :alt: Simulated mean queue length against utilization, matching the
         theoretical curve.
   :width: 100%

   Mean queue length over ten replications, with 95% Student's t intervals,
   against the theoretical curve :math:`\rho^2/(1-\rho)`.

At 97.5% utilization, the estimated mean is 38.90 customers and the
interval spans 31.53 to 46.27. A nearly saturated
queue has long, slow excursions, so each run says less about the mean.
You can inspect the estimate and its uncertainty per point.

.. code-block:: python

   lengths = results[model].avg_queue_length
   summary = lengths.summary()
   print(summary.count, summary.mean, summary.std, summary.standard_error)
   lower, upper = summary.confidence_interval(.95)

.. admonition:: Why every design point sees the same random numbers
   :class: important

   By default, replication *r* uses the same seed at every design point. This
   is called **common random numbers** (CRN). It works like testing two cars on
   the same road in the same weather: a difference then comes from the cars. If the
   17th gap in replication 3 is unusually long at :math:`\rho = 0.5`, it is just as
   unusual at 0.9. :meth:`cimba.Samples.compare` can use
   this pairing to obtain tighter intervals for the change. Pass
   ``seeding="independent"`` to ``Experiment`` if you need independent
   points instead.

From distributions to data
--------------------------

So far our arrivals come from a textbook exponential distribution. In a real
study you would have *data*: timestamps from a door counter, log lines from a
web server. This is where PyCimba differs from most simulation
libraries. The model doesn't change at all. Only the **source** bound to the
input changes.

.. code-block:: python

   import numpy as np
   import cimba as cb
   from cimba import inputs
   from tutorial.tut_1_4 import MM1

   gaps = np.loadtxt("observed_gaps.csv")   # measured inter-arrival times

   model = MM1()
   model.interarrival = cb.sweep(
       inputs.dist.exponential(mean=1 / 0.75),   # the textbook assumption
       inputs.trace(gaps, on_exhausted="wrap"),  # replay exactly what happened
       inputs.generated(lambda rng, n: rng.choice(gaps, size=n),
                        length=2048, prefix_stable=True, on_exhausted="extend"),
   )
   results = cb.Experiment(model, replications=30,
                           window=cb.Window(warmup=100.0, duration=2_000.0),
                           seed=5).run()

   lengths = results[model].avg_queue_length
   print(lengths.mean(), lengths.quantile(.95))
   print(lengths.compare(a=0, b=2))

Here we swept the *source itself*. Three design points run the same compiled
class: one draws from a distribution inside the trial, one replays the
recording, one resamples it. The three inputs are called differently but read
identically: every process still just calls ``self.interarrival.next()``.

They aren't equally random, though. The trace gives every replication the same
arrivals, so only the service times differ. The resample builds new arrivals from
the recorded gaps for each replication.

Each source kind answers a different question:

.. list-table::
   :header-rows: 1
   :widths: 38 62
   :class: input-choices

   * - Source
     - Use it when…
   * - ``inputs.dist.*``
     - you have a theoretical distribution or externally fitted parameters.
   * - ``inputs.trace(data)``
     - you want to replay history exactly, for example to validate the model
       against what really happened.
   * - ``inputs.generated(draw)``
     - your function resamples observations or simulates a new path per replication.
   * - ``inputs.sklearn(fitted)``
     - the prediction uses current state. Pass features to ``predict`` during the trial.

After the run, each input reports what it did:

.. code-block:: python

   record = results[model].interarrival
   record.source      # one provenance description per design point
   record.consumed    # values drawn in every trial, shaped (points, replications)
   record.extended    # how often a resample had to be regenerated longer
   record.prefix(1, 0)  # the exact values trial (point 1, replication 0) saw

A recorded trace is finite. What happens when a trial needs more gaps than
you recorded? You decide with ``on_exhausted``: ``"fail"`` (the default, which
fails the trial with a message naming the input) or ``"wrap"`` (start again
from the beginning). Use ``"end_trial"`` for a successful early stop.
The example opts into extension up to ``max_length``. When a trial needs
more values, PyCimba regenerates a longer row that starts with the same
values and reruns the affected trial.

:doc:`inventory` builds a full study on this idea. The concepts behind it
are in :doc:`../concepts/inputs`.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Free time is lost, but busy time leaves a queue. That is why a system with time
   to spare still has people waiting.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Model
     - A description of the system: its queues, its random inputs and what
       happens in it.
   * - Process
     - Something that acts over time, such as customers arriving. It waits,
       acts and waits again.
   * - Simulated time
     - The clock inside the model. It jumps from one event to the next, so a
       simulated year can take a fraction of a second.
   * - Trial
     - One complete run of the model, from start to end, with its own random
       numbers.
   * - Replication
     - The same setup run again with other random numbers. One trial shows what
       *could* happen. Many show what usually happens.
   * - Design point
     - One setup to try, such as one arrival rate. An **experiment** runs every
       design point for a number of replications.
   * - Utilization
     - The share of time the server is busy.

What you learned
----------------

* A model is a class; annotated fields declare **inputs**, **entities**,
  **outputs**, and later **params**, plain fields, children and references.
* ``@cb.process`` methods are concurrent simulated processes. Blocking calls
  such as ``cb.hold`` and ``get`` suspend them, anywhere in the code.
* ``@cb.on_start`` and ``@cb.on_end`` hooks run before and after the event
  loop.
* A ``Window`` sets warmup, measurement and cooldown, or runs until idle.
* Datasets collect samples; ``capture()`` keeps full histories for plotting.
* ``cb.sweep`` creates design axes; an experiment runs points × replications
  in parallel with common random numbers.
* Inputs separate *what* a model consumes from *how* it is produced, so the
  same compiled model runs on distributions, traces and resamples.

Next, in :doc:`cheese`, processes stop being polite and start fighting over a
shared resource.
