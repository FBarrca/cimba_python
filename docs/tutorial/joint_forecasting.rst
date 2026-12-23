.. _tut_9:

8. Keep related demands together
================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Where should a van stand when two depots share it?

   **You will learn to**

   * draw two forecasts that rise and fall together
   * see how a decision changes when you ignore that link
   * find the price at which the answer flips

   **Builds on** :doc:`forecasting`.

   **Try it.** :download:`forecasts.ipynb <../../tutorial/forecasts.ipynb>` · :doc:`Setup <notebooks>`

In :doc:`forecasting` one warehouse had one series of demand. Now there are two depots, and
they share a spare van. The dispatcher can send it to either depot each morning.

That is a great arrangement if the depots are busy on *different* days: one van does the work
of two. It is a poor one if they are always busy on the *same* day, because the van can only
be in one place. So the answer doesn't depend only on how much each depot sells. It depends
on whether they move together.

We build a **joint forecast** that keeps the two depots together, and compare four ways to
use the van. Then we repeat the experiment with two separate forecasts, and see how much that
mistake changes the answer.

The script is :download:`tutorial/joint_forecasting.py <../../tutorial/joint_forecasting.py>`.
It reuses ``DemandForecast`` from :download:`tutorial/forecasting.py <../../tutorial/forecasting.py>`.

.. code-block:: console

   $ uv run python -m tutorial.joint_forecasting

The distribution network
------------------------

Each depot, North and South, has capacity for 100 deliveries per day.
The planning month covers four five-day working weeks. An additional
van costs €225 per week, or €900 for the month. Its base determines
how many deliveries it can make and which depot it can serve.

* **North or South.** A van based at a depot makes up to 30 additional
  deliveries a day at that depot.
* **Hub.** A centrally based van serves the depot with the larger
  backlog after the regular routes are full. Ties go to North. The
  round trip adds 40 empty kilometres at €0.50 per kilometre and
  leaves time for 15 deliveries. The van stays at the hub if there's
  no backlog.
* **Outsource.** The company hires no van. A contractor handles all
  excess deliveries each day at €12 each.

With a hired van, outstanding deliveries carry over to the next
working day at a cost of €4 per delivery. A delivery postponed from
Friday to Monday incurs one day's delay. On the final Friday the
contractor clears any remaining backlog at €12 per delivery.

The base is a **policy parameter** set before the month begins. The
hub's **dispatch decision** depends on the state of both depots each
morning. This distinction determines what goes in the parameter sweep
and what belongs in the simulation process.

Step 1. Check the dependence between the series
-----------------------------------------------

The example data contain 30 working days of orders. Each row of
``HISTORY`` gives the number of orders at North and South on the same
date. Align the two series by date before fitting the forecasts.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :start-at: from enum
   :end-before: class JointForecast

North exceeded its regular capacity on 11 of the 30 days and South
on 8. If the two events were independent, we'd expect them to coincide
on about three days out of 30 (30 × 11/30 × 8/30). In the data they
coincide on **seven days**.

This matters because the depots share one van. If they are busy on different days,
it can help both. If they are busy on the same day, it can help only one.

The effect on cost is easiest to see by fixing the demand at each
depot at 115 on one day and 85 on each of the other 19 working days.
North's peak falls on Monday. Only the day of South's peak changes.

.. list-table:: Monthly cost by van base
   :header-rows: 1

   * - South's peak
     - North
     - Hub
   * - Monday
     - €960
     - €980
   * - Tuesday
     - €960
     - €940

When both peaks fall on Monday, the hub van makes one trip and 15
deliveries at South wait overnight. The cost is €900 for the van, €20
for the trip and €60 for the delay. With peaks a day apart the van
makes two trips and delivers everything on time. A van based at North
leaves 15 deliveries at South overnight in either case.

Step 2. Sample forecast errors in pairs
---------------------------------------

We fit a separate ``DemandForecast`` to each column of ``HISTORY``.
The two fits are linked when we sample their errors.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :pyobject: JointForecast
   :emphasize-lines: 7,10

``np.column_stack`` pairs the two forecast errors for each historical
day. In this example their **correlation** is 0.85. (At 0 the errors wouldn't follow each other,
and at 1 they would move in step.) When the forecast
underestimates demand at one depot, it tends to underestimate demand
at the other as well.

``rng.choice(..., axis=0)`` samples entire **rows** with replacement.
Each fitted model uses its column of errors to simulate 20 working
days of orders. The result has shape ``(20, 2)``, one row per day and
one column per depot.

The joint bootstrap in :doc:`inventory` sampled blocks of
observed demand across sites. Here we sample pairs of errors, preserving
their dependence within a day. We assume the pairs are independent
across days.

Step 3. Bind the joint forecast
-------------------------------

The network has two ``Series`` inputs, one per depot. Every working day goes like this:

1. Add the new orders to what is left from yesterday.
2. Each depot delivers up to 100 with its regular vans.
3. The extra van helps where the policy sends it.
4. What is still left waits until tomorrow, and we pay for the delay.

The four plans differ only in step 3.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :start-at: class Base
   :end-before: def simulate

Two outputs measure different aspects of the system.

* ``both_busy`` counts days when **new orders** exceed 100 at both
  depots. It depends only on the demand path.
* ``delay_days`` sums the outstanding deliveries at the end of each
  working day. A delivery waiting two working days contributes two
  delay days. This count depends on the path and the dispatch policy.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :pyobject: simulate

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :start-at: forecast = JointForecast(HISTORY)
   :end-before: independent = simulate
   :dedent: 4

The ``columns`` argument names the columns in the order ``generate``
returns them. Both inputs refer to **one draw** from the generator.
On day one ``self.north.now()`` and ``self.south.now()`` read the
two entries of the first row. The next day they read the second row.
We run 10,000 replications of each of the four policies.

Step 4. Inspect one replication
-------------------------------

``prefix(point, replication)`` returns the values supplied to an input.
Stacking the columns reconstructs the joint path. Here are the first
five days and the number of days in the month when both depots
received more than 100 orders.

.. code-block:: python

   north = joint.north.prefix(0, 0)
   south = joint.south.prefix(0, 0)
   orders = np.column_stack((north, south)).astype(int)
   print(orders[:5])
   print(((north > 100) & (south > 100)).sum())

.. code-block:: text

   [[ 91  87]
    [104 102]
    [ 82  97]
    [ 84  93]
    [ 91  92]]
   9

.. figure:: ../static/tut_9_forecast.svg
   :alt: North and South orders for the 20 working days of replication 0.
         On nine days both depots exceed their capacity of 100 orders.
   :width: 100%
   :figclass: forecast-plot

   The two lines follow the same replication. Dots mark days when
   both depots exceed capacity. Each band gives a daily 90% prediction
   interval for one depot across 10,000 replications.

On the first Tuesday the pair is ``[104, 102]``. After the regular
routes leave, North has four outstanding deliveries and South has
two. The hub van serves North. The two deliveries at South fit into
Wednesday's routes, adding €8 in delay costs.

In the second week both depots exceed capacity on three consecutive
days. The backlog on Friday carries over to the following Monday.
A daily interval for each depot tells us how much orders vary at that
depot. To see how often the van is needed at both, we have to look
at both entries **in the same row**.

Step 5. Compare joint and independent sampling
----------------------------------------------

For the second experiment, bind each fitted forecast separately.
PyCimba gives the two inputs independent random streams. This keeps
the demand distribution at each depot and changes how the two series
are paired. The network, policies and costs are unchanged.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :start-at: independent = simulate
   :end-before: print("Days over 100
   :dedent: 4

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :start-at: print("Days over 100
   :end-before: experiments =
   :dedent: 4

.. code-block:: text

   Days over 100 at both depots
   Joint 27.7%, independent 10.7%

.. figure:: ../static/tut_9_joint.svg
   :alt: With joint sampling, orders at the two depots rise and fall
         together. Both depots receive more than 100 orders on 27.7%
         of days, compared with 10.7% under independent sampling.
   :width: 100%
   :figclass: forecast-plot

   Each plot covers 200,000 working days. We group order counts into
   bins four orders wide on each axis. Circle area is proportional to
   the number of days in a bin. Both depots exceed 100 in the upper
   right quadrant.

With joint sampling, large orders at North tend to coincide with
large orders at South. The hub van can still serve only one depot.
Independent sampling spreads the peaks across more days, so the hub
can make more trips and clear more of the backlog.

Monthly cost and service
~~~~~~~~~~~~~~~~~~~~~~~~

Each replication gives one month's delay days, empty kilometres,
outsourced deliveries and cost. As in :doc:`forecasting`,
we calculate the **95% confidence interval for mean monthly cost**
across replications. Days within a month share the same backlog
history.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :start-at: experiments =
   :end-before: print("Hub minus North
   :dedent: 4

.. code-block:: text

   Joint sampling
   Plan       Delay days  Empty km  Outsourced     Mean             95% CI
   Outsource         0.0       0.0       172.1  2065.47  [2042.40, 2088.53]
   North           227.4       0.0        17.7  2021.95  [1992.78, 2051.12]
   South           327.3       0.0        25.5  2515.41  [2477.24, 2553.59]
   Hub             175.4     372.2        11.4  1924.18  [1900.60, 1947.77]
   Independent sampling
   Plan       Delay days  Empty km  Outsourced     Mean             95% CI
   Outsource         0.0       0.0       172.5  2070.14  [2053.40, 2086.87]
   North           232.1       0.0        18.0  2044.05  [2014.61, 2073.49]
   South           327.3       0.0        25.5  2515.65  [2477.57, 2553.73]
   Hub              92.5     483.1         5.5  1577.58  [1567.58, 1587.59]

At €0.50 per empty kilometre the **hub** has the lowest mean cost
under both forecasts. With joint sampling it costs €1,924.18 a month
and incurs 175.4 delay days. Independent sampling gives €1,577.58
and 92.5 delay days.

If every order must be delivered the same day, outsourcing is the
only policy here that guarantees it. We assume the contractor has
enough capacity to clear all excess orders.

Step 6. Find the break-even mileage rate
----------------------------------------

Only the hub van travels empty kilometres. Its dispatch rule depends
on the backlog, so a change in the price per kilometre leaves its
trips unchanged. We can reprice each simulated month without running
the model again.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :pyobject: hub_premium

``cb.Samples`` wraps the new cost array. As in
:doc:`forecasting`, ``compare`` subtracts one policy's
cost from the other's in each replication. A positive difference
means that the hub costs more than North.

.. literalinclude:: ../../tutorial/joint_forecasting.py
   :start-at: print("Hub minus North
   :end-before: if __name__
   :dedent: 4

.. code-block:: text

   Hub minus North (euros per month)
   Rate/km   Sampling          Mean               95% CI
      0.50   Joint           -97.77  [-110.83,  -84.70]
      0.50   Independent    -466.47  [-492.09, -440.86]
      1.00   Joint           +88.33  [ +75.84, +100.82]
      1.00   Independent    -224.94  [-250.13, -199.75]

With joint sampling, the hub saves €97.77 per month at €0.50 per
kilometre. It travels 372.2 empty kilometres a month on average.
An increase of about €0.26 per kilometre uses up that saving.

.. figure:: ../static/tut_9_costs.svg
   :alt: Mean monthly cost at the hub minus the cost at North crosses
         zero at €0.76 per empty kilometre with joint sampling and €1.47
         with independent sampling.
   :width: 100%
   :figclass: forecast-plot

   The dots mark the rates at which the two bases have the same
   estimated mean cost. The bands are 95% confidence intervals for
   the paired cost difference at each rate.

At **€1 per kilometre**, the choice of base depends on the forecast.
Joint sampling favours North by €88.33 per month. Independent sampling
favours the hub by €224.94. Both confidence intervals exclude zero.

To check the dependence assumption, compare the frequency of
simultaneous peaks with orders held out of the fit. Check runs of
consecutive busy days as well, since today's backlog uses part of
tomorrow's delivery capacity.

.. admonition:: The idea to keep
   :class: idea-to-keep

   It matters how much things vary. It matters just as much whether they vary
   together.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Dependence
     - Knowing one series tells you something about the other. Here, a busy day
       at North is often busy at South too.
   * - Correlation
     - A number from -1 to 1 for how much two series move together. At 0 they
       don't follow each other, at 1 they move in step.
   * - Joint forecast
     - A forecast that draws all series together, so they keep moving together.
   * - Backlog
     - Deliveries that couldn't be made today and wait for tomorrow.

What you learned
----------------

* A joint forecast can combine separate fitted models by sampling
  their forecast errors in pairs.
* ``cb.inputs.generated`` with ``columns=`` binds several ``Series``
  inputs to the same sample path.
* When sites share capacity, the dependence between their demands
  can change which policy has the lowest expected cost.

Where next
----------

Both forecasts so far were ready before the month began. Sometimes the information only
arrives during the day. In :doc:`parcel_forecast` a supervisor counts the morning's parcels
and must decide at noon, so the model has to predict *while the simulation runs*.

* :doc:`../guides/custom_sources` shows how to draw a whole batch of
  replications at a time and replay a particular path.
* :doc:`../guides/input_models` shows how to check the inputs.
* :doc:`../guides/comparing` goes further into paired comparisons.
