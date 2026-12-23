.. _tut_14:

12. Draw random outcomes from a classifier
==========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** When should the van leave to find people at home?

   **You will learn to**

   * turn a predicted chance into something that happens or doesn't
   * let one outcome change the next prediction

   **Builds on** :doc:`dispatch_forecast`.

   **Try it.** :download:`classification.ipynb <../../tutorial/classification.ipynb>` · :doc:`Setup <notebooks>`

The models so far predicted a number, and we added an error to it. That doesn't work for a
question with a yes or a no. Nobody is 70% home. A **classifier** predicts a chance, and in
each run of the simulation the customer is either there or not.

A van makes 12 residential deliveries. More customers are home later in
the day, but the driver earns overtime after 19:00. Each missed delivery
costs €12 for a second trip the next day. Overtime costs €1 per minute.
Should the van leave at 14:00, 15:00 or 16:00?

We use the predicted chance to **sample what happens** at each stop. A driver
who finds nobody home leaves sooner, so the outcome at one stop changes
the arrival time at the next.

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

At every door the simulation does what a board game does: it looks up the chance and rolls the
dice. ``draw`` is the roll, a number between 0 and 1 where every value is equally likely.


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

.. figure:: ../static/delivery_risk.svg
   :alt: The chance that nobody is home falls from about half at 14:00 to 5% at 20:00.
         A van leaving at 16:00 meets low risks but works past 19:00.
   :width: 100%
   :figclass: forecast-plot

   The line is the classifier and the dots are the past deliveries. The bars show how
   long each route takes on average. Leaving at 15:00 avoids the worst risks and still
   ends before overtime starts.

.. admonition:: The idea to keep
   :class: idea-to-keep

   A risk of 30% has to go wrong 30% of the time.

Words to remember
-----------------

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

What you learned
----------------

* ``predict_proba`` writes one probability per class into a ``cb.Array``.
* Compare the probability with a uniform draw to decide what happens in this trial.
* Don't always take the most likely outcome. A risk of 30% has to go wrong in 30% of the
  trials.
* Ask for the prediction inside the loop when one outcome changes the next.

Where next
----------

Here the chance described the world, and the simulation rolled the dice. In
:doc:`rush_orders` *we* look at the chance and decide what to do with it.

* :doc:`../concepts/predictions` covers the inputs a fitted model accepts and how to
  inspect its predictions.
* The :ref:`comparison with SimPy <sklearn-simpy-benchmark>` has timings for this example.
