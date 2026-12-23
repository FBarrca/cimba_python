.. _tut_12:

13. Decide with predicted probabilities
=======================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** When should the repair shop turn away work?

   **You will learn to**

   * put a price on a predicted risk
   * see what accepting one job costs the customers who come later
   * check a classifier and replay a decision

   **Builds on** :doc:`delivery_classifier`, for class probabilities.

   **Try it.** :download:`classification.ipynb <../../tutorial/classification.ipynb>` · :doc:`Setup <notebooks>`

A customer needs a repair within three hours. The shop earns €30 if it
finishes in time. If it's late, the shop refunds the €30 and pays €70 in
compensation. If the shop says no, the customer goes elsewhere.

The technician looks at the queue and puts the chance of being late at 25%.
Would you take the job?

For this job alone, yes. Three times out of four we earn €30 and once we
lose €70. That leaves €5 on average. But ten minutes later someone might
walk in with a small repair that we could have done easily. Will we still
have room for it?

The script is :download:`tutorial/rush_orders.py <../../tutorial/rush_orders.py>`.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.rush_orders

What is a job worth?
---------------------

If the chance of being late is *p*, the job earns
30 × (1 − *p*) − 70 × *p* = 30 − 100 × *p* euros on average.

.. list-table::
   :header-rows: 1

   * - Risk of being late
     - 10%
     - 25%
     - 30%
     - 75%
   * - Average earnings
     - +€20
     - +€5
     - €0
     - −€45

So we have a rule to try. **Accept when the predicted risk is below 30%.**
We'll see how it does over a whole day.

Step 1. Estimate the risk at the counter
----------------------------------------

.. literalinclude:: ../../tutorial/rush_orders.py
   :start-at: OPEN = 480
   :end-before: FEATURES = (

The shop opens for eight hours. Customers arrive about 45 minutes apart.
One technician works in arrival order and finishes the jobs already
accepted, even after closing. Each day starts empty.

The technician quotes the work in minutes. The actual repair takes the
quote times a random factor with mean one. When a customer walks in, we know

* ``jobs``, the number of jobs in the shop, including the one being repaired,
* ``backlog``, the sum of their original quotes, and
* ``quote``, the estimate for the new repair.

Our example shop used to accept everyone. ``job_log`` makes 150 days of
records under that rule. Each row has the three numbers above and a label
saying whether the job took more than three hours from arrival to completion.

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: fit

The pipeline puts the three features on a common scale and fits a logistic
regression. We train on the first 1,000 jobs and keep 620 for checking.

Step 2. Check two different things
----------------------------------

**Does PyCimba give the same answers as scikit-learn?** Pass the whole
pipeline so the worker scales the three numbers as it did in training.
The classes are ``[False, True]``, so the second probability is the late risk.

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: risk_input

.. admonition:: Under the hood
   :class: under-the-hood

   Give both implementations the same 620 rows. Compare both probabilities
   on every row. The largest difference here is 0.00000017.

   .. literalinclude:: ../../tutorial/rush_orders.py
      :pyobject: check

**Does a predicted 30% mean about 30% really finish late?** That's called
**calibration**. We can check it on 5,000 new days at the old shop. Group
the jobs by predicted risk, then count how many in each group finished late.

.. figure:: ../static/rush_calibration.svg
   :alt: The old shop accepts every job. Observed late rates are close to
         the predicted risks, though the model is a little pessimistic in the middle.
   :width: 100%
   :figclass: forecast-plot

   On the dashed line the prediction and the share that finished late agree.
   Each dot is a group of jobs in the shop that accepted everyone.

Changing the rule changes the queues we see. We'll check the predictions
again on the jobs each rule accepts.

Step 3. Let customers walk away
--------------------------------

In :doc:`delivery_classifier` we drew a number to decide whether someone
was home. Here we use the probability to **make a decision**. The clock
and the technician will tell us whether the repair was late.

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: RepairShop

The important line is ``continue``. A customer we turn away leaves immediately.
We collect no fee and add no work to the queue. An accepted job earns €30
at the counter. Finishing late costs €100, leaving a net loss of €70.

Suppose one rule refuses customer 6 and another takes the job. Customer 7
should still bring the same repair to both shops. We number customers at
arrival, **before** deciding, and use ``self.slip[job]`` to give each
one the same surprise in repair time. This is the indexed input from
:doc:`dispatch_forecast`.

Step 4. Compare the rules on the same days
-------------------------------------------

.. literalinclude:: ../../tutorial/rush_orders.py
   :start-at: THRESHOLDS =
   :end-before: if __name__

The six rules see the same arrivals, quotes and repair times. Each asks
the classifier about its own queue. The last rule accepts everyone.
Here are the results over 10,000 days.

.. code-block:: text

   1620 past jobs, 11% late. Largest probability difference on held-out jobs: 1.7e-07
   Accept if risk <   Jobs/day   Predicted late   Late/day   Profit/day      95% CI
                0.1       9.72             0.14       0.07       284.83    [283.14, 286.53]
                0.2       9.98             0.23       0.14       285.68    [283.80, 287.55]
                0.3      10.13             0.31       0.21       282.53    [280.51, 284.55]
                0.4      10.21             0.39       0.28       278.26    [276.11, 280.41]
                0.5      10.28             0.46       0.35       273.81    [271.53, 276.10]
         Accept all      10.69             1.10       1.00       220.47    [216.32, 224.62]
   Risk below 0.2 minus below 0.3  +3.15 euros (95% CI [+2.40, +3.89])

**The 20% rule earns €3.15 more per day than the 30% rule.** Over
10,000 days it takes 1,435 fewer jobs, giving up €43,050 in fees. But
745 fewer jobs finish late, saving €74,500 in refunds and compensation.
The paired interval compares the two profits within each day.

The 30% calculation prices one job. It leaves out the **opportunity cost**
of keeping the technician busy when the next customer comes in. The 20%
rule leaves more room. Of the six rules we tried it earns the most here.

Look at the two columns for late jobs. We add up the predicted probabilities
of the jobs we accept, then count how many actually finish late. At 20% the
classifier predicts 0.23 late jobs a day and we observe 0.14. It's pessimistic.
So the comparison tells us how the rules work with *this* classifier. It
doesn't tell us how much of the difference comes from the forecast and how
much from saving capacity. In a real shop, check the risks near the cutoff
on recent jobs. We have no completion times for customers who went elsewhere.

Step 5. Watch two customers come in
-----------------------------------

Turn on recording for a few days. Each request keeps its time, the three
features and the two answers. Look at the fourth and fifth customers in
replication 18.

.. code-block:: pycon

   >>> from tutorial.rush_orders import fit, job_log, risk_input, simulate
   >>> x, late = job_log()
   >>> classifier = fit(x[:1000], late[:1000])
   >>> risk = risk_input(classifier, record=True)
   >>> days = simulate(risk, thresholds=(0.2, 0.3), replications=19)
   >>> for point in (0, 1):
   ...     for call in days.risk.requests(point, 18)[3:5]:
   ...         jobs, backlog, quote = call.features
   ...         print(f"{call.time:5.1f}  {jobs}  {backlog:5.1f}  {quote:4.1f}  {call.values[1]:.1%}")
    85.8  3  147.9  39.1  29.2%
   106.0  3  147.9  23.6  17.1%
    85.8  3  147.9  39.1  29.2%
   106.0  4  187.0  23.6  47.0%
   >>> print(days.accepted[:, 18], days.profit[:, 18])
   [10. 10.] [300. 200.]

Both shops put the fourth customer's risk at 29.2%. The 20% rule says no.
When the smaller repair arrives, its risk is 17.1% and the shop says yes.
The 30% rule takes the fourth job. Now the smaller repair faces a risk of
47% and the shop turns it away. Both shops take ten jobs that day, but
only one finishes all ten in time.

.. admonition:: Under the hood
   :class: under-the-hood

   ``realization`` lets us replay the recorded answers for the same requests.
   Try the first day again with the same rule and seed.

   .. code-block:: pycon

      >>> recording = days.risk.realization(0, 0)
      >>> again = simulate(recording, thresholds=(0.2,), replications=1)
      >>> print(again.profit[0, 0], days.profit[0, 0])
      240.0 240.0

   If you switch to 0.3 on that day, the eighth customer sees another queue
   and replay fails at request 7. To compare rules, keep the classifier bound
   and share the arrivals and repair times.

.. admonition:: The idea to keep
   :class: idea-to-keep

   A job that pays for itself can cost you the next one.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Calibration
     - How closely the predicted chances agree with how often things happen.
   * - Threshold
     - The risk at which the shop starts saying no.
   * - Opportunity cost
     - What we give up by using the technician's time now.
   * - Replay
     - Answer the same prediction requests from a recording.

What you learned
----------------

* Check both the conversion of a classifier and how well its probabilities
  match what happens.
* Give each customer the same repair time across rules, even if some turn the job away.
* Judge the rule over a day, including the jobs that come later.

Where next
----------

We tried six thresholds. Could we do better somewhere between them?
:doc:`optimization` takes us back to the warehouse to learn how to search.

:doc:`../concepts/predictions` explains how predictions during a trial work.
