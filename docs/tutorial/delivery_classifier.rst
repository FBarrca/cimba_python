.. _tut_14:

12. Draw random outcomes from a classifier
==========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** How late can the van leave and still finish by 19:00 on at least 95% of days?

   **You will learn to**

   * turn a predicted chance into something that happens or doesn't
   * let one delivery change the next prediction
   * compare departure times under a limit on overtime

   **Builds on** :doc:`dispatch_forecast`, for predictions that use the clock.

   **Try it.** :download:`classification.ipynb <../../tutorial/classification.ipynb>` · :doc:`Setup <notebooks>`

A van has 12 residential deliveries to make. More people are home later in the day,
so the driver would like to leave as late as possible. But overtime starts at
19:00, and the depot has promised the driver it will happen at most one day in 20.

A missed delivery costs €12 for a second trip tomorrow. Each minute of overtime
costs €1. Which departure has the lowest average cost among those that keep
the promise?

It takes 12 minutes on average to drive to each stop, then six minutes to hand
over the parcel. Leave at 15:20 and even 12 successful deliveries take
12 × 18 = 216 minutes. That gets us to 18:56. Four minutes to spare. Would
you promise the driver that?

The script is :download:`tutorial/delivery_classifier.py <../../tutorial/delivery_classifier.py>`.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.delivery_classifier

Step 1. Estimate the chance of a miss
-------------------------------------

So far we predicted a number and added an error. At the door there are only two
outcomes. Somebody is home or nobody is. A **classifier** gives us the chance
of each.

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :start-at: import numpy
   :end-before: class Van

Time is in minutes after 14:00. The first row of the example log records
100 attempts at 14:00, of which 52 failed. We expand it into 100 examples
with the same arrival time, 52 labelled ``True`` and 48 labelled ``False``.
Logistic regression estimates how the chance of a miss changes through the day.

We assume the customers in the log are like ours. Once we know the arrival
time, we treat each customer's availability as independent of the others.

Step 2. Knock on each door
---------------------------

We drive for between 8 and 16 minutes, with all times in that range equally
likely. On arrival we ask for the probabilities. The order follows
``classifier.classes_``, here ``[False, True]``. The second number is the
chance that nobody is home.

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :pyobject: Van

``predict_proba`` writes the two numbers into the same array at every stop.
Suppose the second number is 0.30. We take one uniform draw between 0 and 1.

* A draw of 0.18 gives a miss. The driver leaves a card and goes after two minutes.
* A draw of 0.73 gives a delivery. Handing over the parcel takes six minutes.

Always choosing the more likely outcome would make every one of these
deliveries succeed. A draw gives us misses about three times in ten.

The difference of four minutes also matters at the **next** door. Suppose we
arrive at 15:32 and the next drive takes ten minutes. After a miss we ask the
classifier about 15:44. After a delivery we ask about 15:48. Each outcome
changes the next question we ask.

Step 3. Try the same route with and without traffic
---------------------------------------------------

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :start-at: DEPARTURES =
   :end-before: def clock

We try six departure times between 15:00 and 15:30. Each gets the same drives
and the same draw at each door within a replication. The chance we compare
that draw with depends on when we get there.

For a second experiment we replace ``travel`` with a trace of twelve values,
all 12 minutes. The average drive stays the same. We still draw an outcome
at every door.

Step 4. Check the promise
--------------------------

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :start-at: def clock
   :end-before: if __name__

Count the routes with **any** overtime. Working ten minutes late counts
once, just like working one minute late. The cost still includes every minute.

The first three results for each departure use variable drives. The last
column shows the chance of overtime with fixed drives. Each row uses 10,000
routes in each experiment.

.. code-block:: text

   Leave   Missed   Cost/route   Overtime risk   If always 12 min
   15:00     2.88        34.56           0.02%              0.00%
   15:10     2.70        32.45           0.60%              0.00%
   15:15     2.61        31.41           2.52%              0.00%
   15:20     2.53        30.70           7.82%              0.00%
   15:25     2.45        30.39          19.22%              6.66%
   15:30     2.37        30.89          36.59%             28.28%
   Cheapest departure meeting the target: 15:15

**15:25 costs least** at €30.39 per route. But the driver stays late on
nearly one day in five. To keep the promise we choose **15:15**. It costs
€1.02 more per route and the driver stays late on about one day in 40.

.. figure:: ../static/delivery_risk.svg
   :alt: At 15:20 fixed drives give zero overtime risk. Variable drives give
         7.82%, above the 5% limit. At 15:15 the risk is 2.52%.
   :width: 100%
   :figclass: forecast-plot

   The two experiments have the same average driving time. They disagree
   about which departures keep the promise.

What happened to the four minutes we had to spare? With fixed drives we
really do have them, even if everyone is home. With variable drives a few
slow journeys can use them up. At 15:20 the driver stays late on 7.82% of
the routes.

These are estimates for this model. If the risk is close to 5%, run more
routes. Also check the driving times against real journeys. A traffic jam
that slows several legs together could make a late finish more likely.

.. admonition:: The idea to keep
   :class: idea-to-keep

   An average journey time can't tell you how often the driver will finish late.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Class probability
     - How likely the model thinks an outcome is.
   * - Uniform draw
     - A random number between 0 and 1, with equal chances for intervals of equal length.
   * - Feedback
     - What happens at one stop changes when we reach the next one.
   * - Service target
     - A promise we want to keep a certain share of the time.

What you learned
----------------

* Check the order of the classes before reading the numbers from ``predict_proba``.
* Sample each delivery from its probability and ask again when you reach the next door.
* First find the departures that meet the target. Then compare their costs.

Where next
----------

Here a predicted chance describes what happens at the door. In :doc:`rush_orders`
the shop looks at a predicted chance and decides what to do.

* :doc:`../concepts/predictions` covers fitted models and their predictions.
* The :ref:`comparison with SimPy <sklearn-simpy-benchmark>` uses fixed drives.
