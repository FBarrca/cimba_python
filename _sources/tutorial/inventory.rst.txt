.. _tut_6:

6. Drive a model with real data
===============================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** How do we replace invented randomness with our own data?

   **You will learn to**

   * drive a model with daily values and with sequences
   * check generated data before you trust them
   * measure whether the choice of input model changes the answer

   **Builds on** :doc:`mm1` and :doc:`harbor`.

   **Try it.** :download:`flow.ipynb <../../tutorial/flow.ipynb>` · :doc:`Setup <notebooks>`

Every model so far invented its randomness: an exponential here, a PERT
there. Real studies start from **data**, such as a few years of daily sales
or a log of delivery delays. The hard questions are about that data. Does a
distribution fit it? Should we replay history or resample it? Does it matter
that the sites' demands move together?

PyCimba treats these as first-class questions. This chapter builds a
supply chain with several levels, or *echelons*, driven by recorded demand and **lead
times** (the days between placing an order and receiving it). It
**checks** the input model before trusting it, and then **compares input
models head to head** in one experiment. The model code never changes along
the way.

The full script is ``tutorial/multi_echelon_inventory.py``; the data is in
``tutorial/data/multi_echelon_inventory/``.

The network
-----------

Six facilities form a tree. An external **source** (node 0) has unlimited
stock. A **distribution centre** (node 1) orders from it and supplies two
downstream sites. One of them, node 3, is a regional warehouse that in turn
supplies nodes 4 and 5:

.. figure:: ../static/supply_network.svg
   :alt: Goods flow from the source to a distribution centre, then to a store and a
         warehouse, and from the warehouse to two more stores. The last two stores
         meet 31% and 26% of their demand.
   :width: 100%
   :figclass: forecast-plot

   The network. The percentages are a result from later in this chapter: something
   goes wrong at the end of the chain.

Every stocking node (1–5) faces daily customer demand (node 3's is zero: it
only serves other nodes) and follows a *base-stock* policy. It watches its **inventory
position**, the stock on hand plus the stock already on order. When that falls to the
**reorder point**, it orders enough from its upstream node to get back to a fixed level,
the **base stock**. Shipments take a base lead time plus a random
number of extra days.

Two kinds of input
------------------

The model consumes two very different kinds of real-world variability:

* **Daily demand** is *indexed by time*. There is one value per day per
  facility, and "today's demand" means the value for today's date, however
  often or rarely the model asks.
* **Extra lead-time days** form a *sequence*. Each shipment takes the next
  value, whenever it happens.

PyCimba has a field type for each:

.. list-table::
   :header-rows: 1
   :widths: 22 38 40
   :class: input-choices

   * - Declaration
     - Read with
     - Meaning
   * - ``cb.Input[T]``
     - ``.next()``
     - A sequence. Each call consumes the next value.
   * - ``cb.Series[T] = cb.Series(step=..., origin=...)``
     - ``.now()``, ``.at(t)``
     - Time-indexed buckets. The value at time *t* belongs to bucket
       ``floor((t - origin) / step)``.

A ``Series`` never "skips" a value because the model read it twice, or
"loses" one because the model didn't read it on a given day. The bucket
depends only on the time.

Base classes and specializations
--------------------------------

All facilities share fields, so they share a base class:

.. literalinclude:: ../../tutorial/multi_echelon_inventory.py
   :pyobject: Facility
   :lines: 1-19

The source and the stocking facilities are subclasses. A subclass inherits
every field and may add its own. Only stocking facilities have demand, so
only they declare the ``Series``:

.. literalinclude:: ../../tutorial/multi_echelon_inventory.py
   :pyobject: StockingFacility
   :lines: 1-10

``cb.Series(step=1.0, origin=1.0)`` makes buckets one day wide, starting at
time 1. The customer-service process holds for a day and then reads
``self.demand.now()``: on day 1 bucket 0, on day 2 bucket 1, and so on.

.. literalinclude:: ../../tutorial/multi_echelon_inventory.py
   :pyobject: StockingFacility.serve_customer
   :dedent: 4

Here is the model as :func:`cimba.diagrams.process_graph` sees it,
before any data is bound (hence ``demand · no source``). Each stocking
facility's ``place_order`` spawns an ``Order`` and puts it into its
upstream's ``orders`` store. ``fulfill_orders`` gets orders and spawns
``Shipment`` models, which read the lead-time input and hand themselves back
to the network. We draw facilities 0 to 2. Facilities 3 to 5 look like 1 and 2:

.. cimba-diagram:: tutorial.multi_echelon_inventory:MultiEchelonInventory
   :hide: facilities\[[345]

Look at what this code does **not** contain: no array, no day counter, no
check for the end of the data. It asks for today's demand and gets it.

The network keeps its facilities in a heterogeneous list,
``facilities: list[Facility]``, and the global lead-time input lives on the
root model because every shipment uses it:

.. literalinclude:: ../../tutorial/multi_echelon_inventory.py
   :pyobject: MultiEchelonInventory
   :lines: 1-5

The class default, ``inputs.trace([0.0], on_exhausted="wrap")``, means "no
extra days" until we bind real data. It gives the model a sensible behavior
out of the box.

Step 1: look at the data
------------------------

.. code-block:: python

   demand, lead_time_delay = load_data()
   demand.shape            # (10000, 5): 10,000 days × stocking nodes 1..5
   lead_time_delay[:10]    # [1. 0. 1. 2. 1. 2. 1. 1. 2. 0.]

Two observations shape our input model:

* The extra lead-time days are small **integers** (0 to 6). A continuous
  distribution would be a poor description. The simplest faithful model is to
  resample the observed values with ``rng.choice(lead_time_delay, size=n)``.
  For continuous data, :doc:`../guides/input_models` shows how to estimate
  distribution parameters externally.
* Demand is a **panel**: five series over the same days. If a heat wave lifts
  sales everywhere, resampling each site independently would break that
  link. A **joint** resample keeps it: it picks the same calendar blocks for
  every site.

Step 2: build and check the demand model
----------------------------------------

.. code-block:: python

   from tutorial.multi_echelon_inventory import stationary

   nodes = range(1, NUM_NODES)
   panel = {node: demand[:, node - 1] for node in nodes}
   mean_block = round(demand.shape[0] ** (1 / 3))       # 22 days

   draw = stationary(demand, mean_block)
   joint = inputs.generated(draw, columns=tuple(map(str, nodes)), tag="facility-demand",
                            metadata={"mean_block": mean_block})

The :ref:`stationary sampler <bootstrap-recipes>` resamples the whole panel. It
builds new histories from random runs of consecutive days, with an average
run of 22 days, and uses the same runs for every member. Indexing it,
``joint["2"]``, gives the source for node 2.

Before using the generated demand, check that it looks like the real thing. We do
this outside PyCimba, with one call for all sites. Two questions matter most: are the
busy days as busy as in the history, and do the sites still move together?

.. code-block:: python

   import numpy as np

   draws = draw(inputs.trace_rng(42, "facility-demand"), 4096)
   active = demand.std(axis=0) > 0
   for values in (demand, draws):
       print(np.quantile(values[:, 0], [.5, .95]))
       print(np.corrcoef(values[:, active], rowvar=False)[-2, -1])

Node 1 has a median of 35.00 in the history and 34.85 in this draw.
The respective 95th percentiles are 148.48 and 150.48. So a typical day and a very
busy day are both about right. The correlation between nodes 4 and 5 is close to zero
in both samples. Node 3 has constant
zero demand, so its correlation is undefined and we exclude it here.
Check several seeds and inspect time dependence as well. See
:doc:`../guides/input_models`.

Step 3: bind the sources and run
--------------------------------

Binding is plain assignment to the model objects:

.. literalinclude:: ../../tutorial/multi_echelon_inventory.py
   :start-at: def bind_history
   :end-before: if __name__

.. code-block:: console

   $ uv run python tutorial/multi_echelon_inventory.py
   Average on-hand by node: [   0.    1755.096  321.631  363.721   56.403   84.804]
   Service level by node: [1.     1.     0.9995 0.     0.3082 0.2617]

The **service level** is the share of customer demand that a node could meet from
stock. (Node 3's is 0 only because it has no customers of its own.) Nodes 1 and 2
meet nearly everything. Nodes 4 and 5, at the end of the chain, meet less than a
third. Both depend on one warehouse, so when it runs low they suffer together. Remember
that for Step 5.

Step 4: ask the inputs what they did
------------------------------------

Every input reports its provenance and consumption:

.. code-block:: python

   store = network.facilities[2]
   record = result[store].demand

   record.source[0]
   # {'method': 'generated', 'column': '2', 'tag': 'facility-demand',
   #  'metadata': {'mean_block': 22}, ...}

   record.consumed[0, :5]     # [359 359 359 359 359]  days read per trial
   record.extended.max()      # 0: no trial ran out
   record.prefix(0, 0)[:5]      # the exact demand trial (0, 0) saw

   result[network].lead_time_delay.consumed[0, :5]   # [40 49 41 40 41] shipments

The source description includes the generator name, tag and metadata.
Version your data explicitly. By default, ``prefix(point, replication)``
regenerates values using the same stream and length. Keep the history
unchanged or use ``record=True`` to retain the actual rows.

How much data is enough?
~~~~~~~~~~~~~~~~~~~~~~~~

We never said how many days of demand to generate. For a ``Series``, PyCimba
computes the number of buckets the window needs,
``ceil((warmup + duration + cooldown − origin) / step)``, and generates at
least that many rows per replication. For sequence inputs like the lead
time, we explicitly request 1,024 values. If a trial reads
past the end, PyCimba **extends** the path up to ``max_length``. The row is
regenerated at double the length and the trial rerun. Our delay sampler is *prefix-stable*: the longer row starts
with exactly the same values. So an extended trial gives exactly the result
it would have given with enough data from the start.
``results.meta.extensions`` counts how often this happened.

Step 5: compare input models head to head
-----------------------------------------

Does keeping the sites' days aligned actually matter for the answer? Put the
two input models side by side in one experiment. Each facility's demand
becomes a two-valued sweep: joint member or independent stationary
bootstrap. These five sweeps must move **together**. We want "all joint" versus
"all independent", not 2⁵ mixtures. That's what ``cb.sweeps`` (plural) is
for:

.. code-block:: python

   network = MultiEchelonInventory()
   bind_history(network, demand, lead_time_delay)
   independent = {n: inputs.generated(stationary(panel[n], mean_block))
                  for n in nodes}
   axes = cb.sweeps(*[[joint[str(n)], independent[n]] for n in nodes])   # linked
   for n, axis in zip(nodes, axes):
       network.facilities[n].demand = axis

   result = cb.Experiment(network, replications=50,
                          window=cb.Window(duration=360.0), seed=123).run()

   # Student's t intervals use the optional pycimba[stats] extra.
   for n in (1, 2, 4, 5):
       store = network.facilities[n]
       change = result[store].service_level.compare(a=0, b=1)
       lower, upper = change.confidence_interval(.95)
       print(f"{n} {change.count} {change.difference:+.4f} [{lower:+.4f}, {upper:+.4f}]")

.. code-block:: text

   1 50 +0.0005 [-0.0001, +0.0011]
   2 50 -0.0007 [-0.0018, +0.0004]
   4 50 -0.0467 [-0.0891, -0.0044]
   5 50 -0.0376 [-0.0738, -0.0015]

For the DC and node 2 the choice makes no detectable difference. For nodes 4
and 5, which share the regional warehouse, resampling each site
independently **lowers the estimated service level by about 4 percentage
points**, and the paired intervals exclude zero. The input model is a
modeling decision with consequences, and now you can measure them.

Two details make this comparison sharp:

* Both design points run with the same replication seeds, and the lead-time
  input has its own stream, identified by its place in the model. Every
  shipment delay is therefore identical across the two points. Only the
  demand model differs.
* ``compare`` pairs replication *r* of point 0 with replication *r* of point
  1, which removes most of the run-to-run noise.

The same pattern compares any input models: a fitted AR model
(``inputs.generated(Autoregression(history))`` in :doc:`../guides/input_models`) against a block bootstrap, a trace
against a resample, or a fitted distribution against the data it was fitted
to.

.. admonition:: The idea to keep
   :class: idea-to-keep

   How you describe the randomness is a decision too. Measure what it does to your
   answer.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Echelon
     - A level in a supply chain, such as the distribution centre or the
       stores.
   * - Inventory position
     - Stock on hand plus stock already on order. With 20 on the shelf and 50
       on the way, it is 70.
   * - Reorder point
     - Order when the inventory position falls to this level.
   * - Base stock
     - The level that an order brings the stock back to.
   * - Lead time
     - The time between placing an order and receiving it.
   * - Bootstrap
     - Make new, realistic histories by drawing from the recorded one. A
       **block** bootstrap draws runs of days, so a busy day is still followed
       by the day that really came after it.
   * - Joint
     - Drawn together. If one store has the numbers of 3 May, so do the others.

What you learned
----------------

* ``Input[T]`` is a sequence (``next()``); ``Series[T]`` is time-indexed
  (``now()``, ``at(t)``). Model code never manages cursors, lengths or the end
  of the data.
* The input workflow is **look → choose → check → bind → run → inspect →
  compare**.
* Return whole rows from one function and bind named columns with
  ``inputs.generated`` to keep sites aligned. Check each site's distribution and the
  correlations between sites before you use them.
* Results carry provenance (``source``), consumption (``consumed``,
  ``extended``) and replay (``rows``) for every input.
* Linked sweeps (``cb.sweeps``) compare input models head to head under
  common random numbers.

Where next
----------

You can now build a model and drive it with what happened in the past. But the decisions you
want to make are about next month. In :doc:`forecasting` the past becomes a forecast, and
the forecast becomes many months that could happen.

For more on what you have seen so far:

* :doc:`../concepts/index` explains each idea more precisely, including edge
  cases the tutorial glossed over.
* :doc:`../guides/index` has focused recipes for recurring jobs.
* :doc:`../architecture/index` shows how the pieces fit together inside.
