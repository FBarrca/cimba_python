.. _tut_8:

8. The 10:00 truck
==================

In :doc:`chapter 6 <inventory>` we resampled blocks of past demand to drive
the inventory model. Suppose you already forecast tomorrow's orders every
evening. Can you use that forecast in Cimba? And if you've only got *one*
forecast, where do you get a thousand different mornings?

In this chapter we'll fit a forecasting model with **statsmodels**, draw
**sample paths** from it and use them in a **Monte Carlo experiment**.
Our question is much the same as it was for the call centre in
:doc:`chapter 7 <optimization>`. How many people do we need on the morning
shift?

The full script is :download:`tutorial/forecasting.py <../../tutorial/forecasting.py>`.
The development environment includes statsmodels.

.. code-block:: console

   $ uv run python -m tutorial.forecasting

.. contents:: In this chapter
   :local:
   :depth: 1

The warehouse
-------------

Two packers start work at 08:00. Every half hour the sales office sends
them a batch of orders to pack. At 10:00 the truck leaves, ready or not.
We want **every order** on the truck on at least 95% of mornings. We can
borrow a third packer for the last hour. Do we need one?

Suppose there are 40 orders and each takes four minutes to pack. That's
80 minutes' work apiece, and the packers have two hours. How could they
possibly miss the truck?

.. list-table::
   :header-rows: 1

   * - Morning
     - 08:00
     - 08:30
     - 09:00
     - 09:30
     - Left behind
   * - First
     - 10
     - 10
     - 10
     - 10
     - **0**
   * - Second
     - 8
     - 8
     - 8
     - 16
     - **2**

On the first morning they're through by 09:50. On the second, each
packer gets eight orders at 09:30. Eight times four is 32 minutes. The
last two orders are ready at 10:02.

So it matters *when* the orders arrive. It also matters how long each
one takes to pack, and whether a packer is free when it arrives.

An order is a model too
-----------------------

Like the visitors in :doc:`the amusement park <park>`, orders come and go
during a trial. Each knows which warehouse it belongs to and how many
minutes of work it needs.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: import numpy
   :end-before: # Each row

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: Order

Notice the two releases. ``packers.release()`` frees the packer, who can
now take the next order in the queue. ``cb.release(self)`` disposes of
the order itself.

The warehouse owns the packers, a ``Resource`` with capacity two. It
spawns an ``Order`` for each order in a batch. Batch 2 is the *third*
batch, at 09:00. That's when we can raise the capacity to three.

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: Warehouse
   :emphasize-lines: 2-3

Here again are the two kinds of input we met in chapter 6.

* ``packing_time`` is a **sequence**. Each new order takes the next
  packing time, uniformly distributed between three and seven minutes.
* ``orders`` is a **time series**. At time 0, ``self.orders.now()`` gives
  the size of the 08:00 batch. At time 30 it gives the 08:30 batch, and
  so on.

We've supplied a distribution for ``packing_time``. What do we supply for
``orders``?

Step 1: look at the data
------------------------

Here are eight mornings' worth of orders, oldest first. Count the orders
the sales office *sent* to the warehouse. If you count only the ones
that got onto the truck, you'll miss some of the demand on precisely
the mornings you're most interested in.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: # Each row
   :end-before: class OrderForecast

Look down the first column and then the third. The biggest 08:00 batch
has nine orders. The *smallest* 09:00 batch has nine.

We could replay yesterday with ``cb.inputs.trace(HISTORY[-1])``. That
would give us 6, 10, 15 and 12 orders, every time. We could draw four
counts at random with ``cb.inputs.bootstrap.iid(HISTORY.ravel())``, but
then a batch of 15 would be just as likely at 08:00 as at 09:00. We'd
like the 09:00 rush to turn up in our simulations, with some uncertainty
about how big it will be.

Step 2: fit a forecast
----------------------

How many packers we put on the shift makes no difference to the orders
the sales office sends us. So we can fit the forecast once, check it
against mornings we kept aside and use it for both staffing plans. We'll
do the fitting in Python, using `exponential smoothing`_ from statsmodels.

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: OrderForecast

There are two quite separate jobs here.

1. ``__init__`` **fits** the model once. ``np.ravel`` reads the rows in
   time order. A season is one morning, so the pattern repeats every four
   observations. The model estimates the overall level of demand and how
   much each of the four batches typically adds to or subtracts from it.
2. ``generate`` **samples** one possible morning. Suppose the model
   predicted 12 orders and 15 turned up. The error, or *residual*, was
   +3. We centre the historical errors about zero, draw four of them and
   let `statsmodels simulate`_ the morning, updating the forecast as it
   goes. Finally we round to whole orders and make sure none are negative.

How much of that does Cimba need to know? Just that your object has a
``generate(rng, length)`` method that returns ``length`` values. If your
forecasting package already draws whole sequences, you can simply return
one of them.

Step 3: bind the input and run
------------------------------

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: simulate
   :emphasize-lines: 2, 4-5

``cb.inputs.generated(forecast)`` makes the forecast an **input source**.
That's the whole connection between statsmodels and the warehouse.

Where did we tell the forecast to draw four batches? We didn't. Cimba
works out how many it needs from the window and the ``Series`` step.
120 minutes divided by 30 gives ``length=4``. Cimba supplies a NumPy
random generator, ``rng``, for each replication. All four counts are
ready by the time the warehouse opens.

Step 4: follow a few sample paths
---------------------------------

Ask statsmodels for a point forecast and you get the four means, about
7.4, 9.8, 12.3 and 11.4 orders. But the packers never get 7.4 orders.
In replication 0 they get 8, 13, 11 and 12. One possible history like
that, in time order, is a **sample path**.

We've been doing **Monte Carlo simulation** since chapter 1. Draw a
possible history, run the model and measure something. Repeat with
independent draws and average the measurements. Here the measurement is
particularly simple. Did every order make the truck? A yes counts as 1,
a no as 0. Their average estimates the probability we're after.

Let's look at a few of the mornings we actually drew.

.. code-block:: python

   morning = simulate()
   for r in (1, 12, 52, 3, 582):
       batches = morning.orders.prefix(0, r)
       print(f"{r:3}", batches.astype(int), morning.unfinished[:, r].astype(int))

.. code-block:: text

     1 [ 5 10 11  9] [0 0]
    12 [ 7 12 16 12] [6 0]
    52 [ 8 13 12 16] [7 1]
     3 [ 7 10 11 12] [1 0]
   582 [ 7 10 11 12] [0 0]

The first four numbers after the replication number are the batch
sizes. The last two are the orders left behind, first with two packers
and then with a third joining at 09:00.

* On morning 1 either crew will do. On morning 12 the extra packer gets
  six more orders onto the truck. On morning 52 even three packers leave
  one behind.
* Now look at 3 and 582. **Exactly the same batches**, yet two packers
  manage it on one morning and miss on the other. Why? There's a second
  random input. Try ``morning.packing_time.prefix(0, 3)`` and compare it
  with ``morning.packing_time.prefix(0, 582)``.

But didn't we set ``seed=42``? We did, for the whole *experiment*. Each
replication gets its own seed. Run the experiment again and you'll get
the same sequence of mornings.

Now read *across* a row. Both staffing plans see the same batches and
each order keeps its packing time. What can change is when it gets to
start. We used the same trick, **common random numbers**, in
:doc:`the harbor <harbor>`. Our 2,000 trials give us 1,000 independent
mornings, each tried twice.

Step 5: read the answer
-----------------------

At 10:00, ``unfinished`` counts orders still in the queue *and* those
still being packed. Testing it for zero gives us a table of yeses and
nos, one row per staffing plan and one column per morning.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-after: morning = simulate()
   :dedent: 4

.. code-block:: text

   Mornings with every order packed by 10:00
   Two packers throughout            34.5%
   Third packer joins at 09:00       99.8%

.. figure:: ../static/tut_8_paths.svg
   :alt: Three sample paths of order counts. As we include more mornings,
         the estimated probabilities settle near 34.5% and 99.8%.
   :width: 100%

   The three sample paths on the left are replications 1, 12 and 52.
   On the right each point is the fraction of mornings *so far* on
   which every order made the truck.

Two packers managed it 345 times out of 1,000. With the extra packer
they managed it 998 times. For this warehouse **we'd borrow the packer**.
Only the second plan meets our 95% target.

How many mornings are enough?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Try ``on_time[0, :10].mean()``. After ten replications we'd have said 40%
for two packers. After a hundred we'd have said 31%. After a thousand
we have 34.5%.

How precisely have we measured the *improvement*? As in chapter 7 we
can compare the two plans morning by morning. On morning 12 the score
goes from 0 to 1. On mornings 1 and 52 it stays the same.

.. code-block:: python

   gain = on_time.compare(a=0, b=1)
   print(f"{100 * gain.difference:.1f} percentage points "
         f"(SE {100 * gain.standard_error:.1f})")

.. code-block:: text

   65.3 percentage points (SE 1.5)

If we repeated the whole experiment with fresh seeds, the 65.3 would
vary from run to run. The **Monte Carlo standard error**, 1.5 percentage
points, estimates the standard deviation of those answers. To halve it
we'd need about four times as many replications.

Would drawing another 3,000 mornings tell us whether we have a good
forecast? For that we need *real* mornings. For instance, we drew the
errors independently. Check whether the 09:00 and 09:30 batches both
exceed their forecasts more often in the data we kept aside than in
our simulations.

What you learned
----------------

* You can fit a forecast in Python and bind it to a ``Series`` with
  ``cb.inputs.generated``. The warehouse still reads ``self.orders.now()``.
* A **sample path** is one possible history. Monte Carlo simulation
  averages results over many such histories.
* Replications give us different mornings. A sweep with common random
  numbers lets us try the *same* morning under different staffing plans.

Where next
----------

* :doc:`../guides/custom_sources` shows how to draw several related
  series together or generate a whole batch of replications in one call.
* :doc:`../guides/input_models` shows how to check the inputs.
* :doc:`../guides/comparing` goes further into paired comparisons.

.. _exponential smoothing: https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html
.. _statsmodels simulate: https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.HoltWintersResults.simulate.html
