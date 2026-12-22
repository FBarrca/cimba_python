.. _tut_14:

Classifying delivery attempts with scikit-learn
===============================================

A van makes 12 residential deliveries. More customers are home later in
the day, but the driver earns overtime after 19:00. Each missed delivery
costs €12 for a second trip the next day. Overtime costs €1 per minute.
Should the van leave at 14:00, 15:00 or 16:00?

In :doc:`rush_orders` we used a probability to decide whether to accept
a job. Here we'll use a probability to **sample what happens**. A driver
who finds nobody home leaves sooner, so the outcome at one stop changes
the arrival time at the next.

.. rubric:: Key ideas

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Class probability
     - How likely each outcome is, such as a 30% chance that nobody is home.
   * - Sampling an outcome
     - Drawing what happens, so that it goes wrong in about 30% of the trials.
   * - Uniform draw
     - A random number between 0 and 1, where every value is equally likely.
   * - Feedback
     - What happens at one stop changes the next one. Here a miss makes the van
       arrive earlier.

Run the example
---------------

The complete example is in
:download:`delivery_classifier.py <../../tutorial/delivery_classifier.py>`.
Install ``pycimba[sklearn]`` to run the script, or run it from the
repository root with

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.delivery_classifier

Train a classifier
------------------

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :language: python
   :start-at: import numpy
   :end-before: class Van

Time is in minutes after 14:00. The first row of this illustrative
log records 100 attempts at 14:00, of which 52 failed. We expand the
row into 100 training examples with the same arrival time, 52 labelled
``True`` and 48 labelled ``False``. Logistic regression estimates how the
probability of failure varies with arrival time.

We assume the historical deliveries are representative of this route
and that, given the arrival time, each customer's availability is
independent of the other customers'.

Ask for probabilities
---------------------

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :language: python
   :start-at: DEPARTURES
   :end-before: def main

We pass the fitted classifier to ``cb.inputs.sklearn``. PyCimba
recognizes the classifier and prepares it once. Each worker can now ask for both class probabilities as the
route progresses.

The order is the same as in ``classifier.classes_``, here
``[False, True]``. The first value gives the probability of a successful
delivery and the second gives the probability of a miss.

Sample each delivery
--------------------

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :language: python
   :pyobject: Van

It takes 12 minutes to drive to each stop. On arrival, ``predict_proba`` passes
the current time to the classifier and writes its two predictions into
the same two-element array each time.

Suppose the probability of a miss is 0.30. A uniform draw of 0.18 gives
a miss and the driver leaves after two minutes. A draw of 0.73 gives a
successful delivery and the driver leaves after six minutes. If we always
chose the more likely class, every stop with a 30% risk would succeed. The simulated
van would then miss far too few customers, and leaving early would look better than
it is.

For a van leaving at 15:00, the first prediction is at 15:12. The
second is at 15:26 after a miss or 15:30 after a success. This is why
we ask for a prediction inside the loop.

Compare departure times
-----------------------

.. literalinclude:: ../../tutorial/delivery_classifier.py
   :language: python
   :pyobject: main

Each departure time uses the same uniform draw for a given stop and
replication. The probability used with that draw depends on when the
van reaches the stop in that trial.

.. code-block:: text

   Leave   Missed   Overtime   Cost/route     95% CI
   14:00     4.11       0.00        49.30   [48.90, 49.69]
   15:00     2.88       0.00        34.51   [34.16, 34.87]
   16:00     1.93      28.29        51.42   [51.22, 51.62]

Across 10,000 routes per departure time, leaving at 15:00 gives the
lowest mean cost. Waiting another hour saves almost one repeat trip
per route, worth about €11, and adds about €28 in overtime. The 95%
intervals describe the precision of the estimated mean cost per route.

This is the last page on Cimba concepts. :doc:`sequential_decision_analytics` uses
these features to choose a policy for a bottling plant.

For more on the inputs a fitted model accepts and how to inspect its
predictions, see :doc:`../concepts/predictions`.

For timings with 1, 8 and 16 workers, see the
:ref:`comparison with SimPy <sklearn-simpy-benchmark>`.
