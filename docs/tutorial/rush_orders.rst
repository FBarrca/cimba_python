.. _tut_12:

13. Decide with predicted probabilities
=======================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Which rush jobs should the shop accept?

   **You will learn to**

   * use a predicted risk to say yes or no
   * work out the best threshold by hand and check it
   * record a day and replay it

   **Builds on** :doc:`delivery_classifier`, for class probabilities.

In :doc:`delivery_classifier` a predicted chance decided whether the customer was home. Now
a predicted chance goes to someone who has to make a choice.

A repair shop takes jobs for eight hours a day. A customer can pay €30
to have a job back within three hours. If the shop misses that promise,
it refunds the fee and pays €70 in compensation, so a late rush job
costs €100 in total. Which rush jobs should the shop accept?

The answer depends on how busy the shop is when the customer walks in.
A job that arrives to an empty bench is almost certainly on time. A job
that arrives behind four others may not be. The shop has a log of past
jobs, so we'll train a **classifier** that estimates the risk of a late
job from the state of the shop at arrival.

We can't draw those risks before the simulation starts, because the
state of the shop only exists inside a running trial. Instead, each
arrival asks the classifier for a prediction. We train it with
scikit-learn, bind it with ``inputs.sklearn`` and let each simulation worker evaluate
it, as before.

This chapter covers the full workflow:

1. Train a scikit-learn pipeline on past jobs.
2. Bind the classifier and check its probabilities.
3. Ask for a prediction from inside a process.
4. Compare policies over 10,000 simulated days.
5. Record the predictions of one day, then audit and replay them.

The script is :download:`tutorial/rush_orders.py <../../tutorial/rush_orders.py>`.
It needs ``pycimba[sklearn]``.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.rush_orders

The shop
--------

.. literalinclude:: ../../tutorial/rush_orders.py
   :start-at: OPEN = 480
   :end-before: FEATURES = (

Customers arrive about every 45 minutes. Each job gets a quote for the
work, 36 minutes on average, but the actual work takes the quote times
a random factor with mean 1. One technician repairs jobs in arrival
order. Every customer is offered the rush service, and accepts it if
the shop offers it.

Step 1. Train on past jobs
--------------------------

Each row of the job log describes the shop when a job arrived:

* ``jobs``, the number of jobs in the shop, including the one being
  repaired;
* ``backlog``, the quoted minutes of those jobs;
* ``quote``, the quoted minutes of the new job.

The label says whether the job came back more than three hours later.
We don't have a real shop's records, so ``job_log`` makes 150 days of
example jobs with the same arrival and repair process.

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: fit

The pipeline standardizes the three features and fits a logistic
regression. We train on the first 1,000 jobs and keep the other 620
for checking.

Step 2. Bind the classifier and check its probabilities
-------------------------------------------------------

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: risk_input

The decision depends on the probability of a late return. The
classifier returns one value for each class, in the
order of ``classifier.classes_``. Here the first value is the probability
of an on-time return and the second is the probability of a late return.

We pass the **whole pipeline** so the worker applies the fitted scaler
before the regression. PyCimba converts the pipeline once.

The worker uses float32 features. To check the conversion, run one
trial per held-out job and compare both probabilities with scikit-learn.

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: check

.. code-block:: text

   1620 past jobs, 11% late. Largest probability difference on held-out jobs: 1.7e-07

A difference of 1.7e-7 in a probability is harmless here. With a tree
model, a feature that lies exactly on a split can take a
different branch in float32. See :doc:`../guides/custom_sources`.

Step 3. Ask for a prediction at each arrival
--------------------------------------------

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: RepairShop

``risk`` is an ordinary ``cb.Input[float]``. At each arrival the process
calls

.. code-block:: python

   self.risk.predict_proba(self.probabilities, self.jobs, self.backlog, quote)

The three features follow the order of the training columns. PyCimba
checks that a call passes three features, but not which is which, so
keep the order the same as in the job log. ``jobs`` is an integer and
``backlog`` and ``quote`` are floats. The worker converts all three to float32.

The classifier returns two probabilities, for on time and for late.
``predict_proba`` writes both into the ``probabilities`` array, which must have
exactly that length. ``predict`` would fail the trial here, because it
expects a single value.

The prediction takes no simulation time. The process reads the late
risk, decides whether to offer the rush service, and adds the job to
the queue. The ``repair`` process updates ``jobs`` and ``backlog`` as
each job finishes, so the next arrival sees the shop as it is then.

Step 4. Compare thresholds
--------------------------

.. literalinclude:: ../../tutorial/rush_orders.py
   :pyobject: simulate

We keep the feature and class names in ``metadata``. PyCimba stores them in the
results next to the model's SHA-256 fingerprint, which documents what
each prediction meant.

The threshold is a ``cb.Param``, so a sweep compares six policies on
the same 10,000 days. With a threshold of 1.0 the shop accepts every
rush job.

.. code-block:: text

   Accept if risk <   Rush/day   Late/day   Profit/day      95% CI
                0.1       8.58       0.06       251.11    [249.37, 252.85]
                0.2       9.18       0.13       262.04    [260.14, 263.94]
                0.3       9.49       0.21       264.33    [262.29, 266.37]
                0.4       9.70       0.27       264.08    [261.92, 266.24]
                0.5       9.85       0.33       262.36    [260.07, 264.65]
                1.0      10.69       1.00       220.49    [216.34, 224.64]
   Risk below 0.3 minus accept all  +43.84 euros (95% CI [+40.93, +46.74])

Accepting every rush job means one late job a day on average. Turning
away the riskiest jobs earns **€43.84 more per day**.

We can also work out the best threshold by hand. An on-time job earns €30 and a late
one loses €70. If the risk of being late is *p*, a rush job earns
30 × (1 − *p*) − 70 × *p* = 30 − 100 × *p* on average. That is above zero when *p* is
below 0.3. The simulation agrees, as long as the classifier's probabilities are
accurate: of the jobs with a risk of 0.3, about 30% should really be late. The paired difference between
0.3 and 0.4 is +€0.25 (95% CI [−0.19, +0.68]), too small to tell apart.
Against 0.2 it is +€2.29 (95% CI [+1.77, +2.80]).

Accepting a rush job doesn't move it up the queue, so the threshold
never changes the state of the shop. Every policy therefore asks for
the same predictions on the same day. If rush jobs jumped the queue,
the features would differ between policies and so would the
predictions. That is the case a prediction made during the trial
handles and a path drawn in advance can't.

Step 5. Record a day and replay it
----------------------------------

With ``record=True`` the results keep every request: its simulation
time, features and returned values.

.. code-block:: pycon

   >>> risk = risk_input(classifier, record=True)
   >>> day = simulate(risk, thresholds=(0.3,), replications=1)
   >>> for call in day.risk.requests(0, 0):
   ...     jobs, backlog, quote = call.features
   ...     print(f"{call.time:6.1f}  {jobs}  {backlog:6.1f}  {quote:5.1f}   {call.values[1]:.2f}")
     34.0  0     0.0   66.6   0.01
     86.9  0     0.0   16.7   0.00
    111.1  0     0.0   77.0   0.01
    166.5  1    77.0   49.5   0.04
    173.0  2   126.5   29.9   0.10
    204.2  3   156.5   78.1   0.75
    206.5  4   234.5   24.7   0.79
    253.3  4   182.3   13.9   0.33
    287.9  3   116.7   62.4   0.32
    397.4  2    76.3   33.1   0.03
   >>> print(day.accepted[0, 0], day.profit[0, 0])
   6.0 180.0

At 204 minutes three jobs and 156 quoted minutes were ahead of a long
job, and the risk jumped to 0.75. The shop turned away four of the ten
rush requests and earned €180.

``realization`` turns that record into a source we can bind again.
The workers then answer each request from the recording.
Here we replay the day with both thresholds.

.. code-block:: pycon

   >>> shop = RepairShop()
   >>> shop.risk = day.risk.realization(0, 0)
   >>> shop.threshold = cb.sweep(0.3, 1.0)
   >>> again = cb.Experiment(shop, replications=1, seed=12).run(on_failure="raise")[shop]
   >>> print(again.accepted.values.ravel(), again.late.values.ravel(), again.profit.values.ravel())
   [ 6. 10.] [0. 1.] [180. 200.]

The first point reproduces the day exactly. On this day accepting
everything would have earned €20 more: one of the four risky jobs was
late, the other three weren't. That's one day, though. Over 10,000 days
the 0.3 threshold earns €43.84 more.

A replay is strict. Every request must match the recording: the same
time, features and number of values. A different day doesn't match.

.. code-block:: pycon

   >>> other = cb.Experiment(shop, replications=1, seed=13).run()
   >>> print(other.failure_reasons[0, 0])
   repairshop.risk: replay mismatch at request 0

Replays only make sense when the requests stay the same. Here that holds
because the threshold doesn't change the queue. For policies that change
the features, keep the classifier bound and compare them with the same seeds.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Classifier
     - A model that predicts which group something belongs to. Here: late or on
       time.
   * - Class probability
     - How likely the classifier thinks each group is, such as an 80% chance of
       late.
   * - Threshold
     - The risk above which we say no.
   * - Held-out data
     - Past jobs that weren't used for training, so they show how the model
       does on new ones.
   * - Replay
     - Run the same day again with the recorded predictions.

What you learned
----------------

* Give ``inputs.sklearn`` the complete fitted pipeline. Check the
  converted predictions on held-out rows before a study.
* Call ``predict_proba`` on the classifier input to write one
  probability per class into a ``cb.Array``, in ``classifier.classes_`` order.
* Pass the features in training order. Store their names in
  ``metadata``.
* ``record=True`` keeps each request. ``requests(p, r)`` shows them and
  ``realization(p, r)`` replays them without the classifier, failing the trial
  if a request differs.

Where next
----------

Look back at the last seven chapters. Most had a setting that decides what we do: bring the
pallet forward below 40 cases, book the sorter above 150 parcels, refuse the job above some
risk. We tried a few values and took the best. :doc:`optimization` lets the computer do
that search.

:doc:`../concepts/predictions` explains how predictions during a trial
work, and :func:`cimba.inputs.sklearn` lists the supported estimators and options.
