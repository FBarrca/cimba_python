10. When does a forecast help?
==============================

The bottling plant now runs promotions. In a promotion week customers want
about twice as much of a drink, and the week after they want less. ``MostUrgent``
from :doc:`tuning` knows nothing about this. It sees the stock fall and reacts.

A forecast sounds like the obvious improvement. We'll train one, check that it
is accurate, and put it in the rule. The plant then costs **€514 a week more**.

In this chapter we find out why, fix the policy so the forecast pays, and
work out what a perfect forecast would be worth. That last number tells you
how much effort forecasting deserves.

The script is :download:`tutorial/bottling_forecast.py <../../tutorial/bottling_forecast.py>`.
It runs in about a minute and needs the ``sklearn`` and ``optimize`` extras.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_forecast

.. rubric:: Key ideas

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Forecast error
     - How far the forecast is from what really happens.
   * - Trust
     - How much of the forecast the policy uses. 0 ignores it, 1 believes it
       completely.
   * - Outlook
     - The forecast for the next week compared with normal demand. 1.6 means
       60% more than normal.
   * - Perfect forecast
     - A test with a forecast that is always right. It shows the most that any
       forecast could be worth to this policy.

.. contents:: In this chapter
   :local:
   :depth: 1

Train the forecast
------------------

We want each drink's demand over the next seven days. The model gets four
numbers that the plant really knows at midnight:

* orders over the last seven days, and over the seven days before that
* the share of promotion days in the next seven days, from the marketing
  calendar
* the share of promotion days in the last seven days

Each drink gets its own linear regression, fitted on three years of past
orders. We count what customers **ordered**, not what was shipped. Shipments
would make a drink that was out of stock look unpopular.

To see what the calendar adds, we also fit a version that only sees past
orders. Here is how far each forecast is off on orders it hasn't seen, as a
share of mean demand.

.. code-block:: text

   Mean absolute error of next week's demand
     Always the mean     0.395
     Recent orders       0.381
     Orders and calendar 0.305

With the calendar, the error is 23% lower than when we always assume the mean.

Make the forecast inside the simulation
---------------------------------------

The forecast depends on the orders of each simulated quarter, so it has to be
made while the simulation runs. ``ForecastDrink`` adds a process that wakes up
at midnight, asks the model and then records the orders of the next day.

.. literalinclude:: ../../tutorial/bottling_forecast.py
   :pyobject: ForecastDrink

``cb.inputs.sklearn`` binds the fitted regression, and ``predict`` passes the
four features in the order used for training. The calendar is a ``Series`` that
the drink may read ahead, because promotions are planned weeks in advance. It
never reads ``trend``, the true demand level.

.. literalinclude:: ../../tutorial/bottling_forecast.py
   :pyobject: forecasting_plant

``generated`` returns the trend and the calendar as two columns of the same
draw, so a promotion in the calendar always comes with its extra demand.
See :doc:`../concepts/predictions` for more on fitted models as inputs.

Put it in the rule
------------------

``MostUrgent`` asks two questions, and both depend on days of cover:

1. Which drink will run out first?
2. Has the current run lasted long enough?

A forecast changes how many days the stock will last. We could use it for both
questions, for one, or only partly. So the new policy has two extra settings
between 0 and 1. With a trust of 0 it assumes mean demand, exactly as before.
With a trust of 1 it takes the forecast at face value.

For example, there are 100 pallets of Lemon, which normally sells 25 a day. The
forecast says 60% more than normal.

.. list-table::
   :header-rows: 1
   :widths: 20 50 30
   :class: input-choices

   * - Trust
     - Demand the policy expects
     - Days of stock
   * - 0
     - 25 a day
     - 4.0
   * - 0.25
     - 25 × (1 + 0.25 × 0.6) = 28.75 a day
     - 3.5
   * - 1
     - 25 × 1.6 = 40 a day
     - 2.5

.. literalinclude:: ../../tutorial/bottling_forecast.py
   :pyobject: TrustForecast

First we set both trusts to 1, and tune ``start`` and ``target`` again for each
forecast.

.. code-block:: text

                          Start Target       Trust  Lost  Cost/week  vs none          95% CI
   No forecast             7.25   12.5 0.00 / 0.00  42.7     12,553
   Orders, full trust       7.5  11.25 1.00 / 1.00  46.0     13,058     +505    +470 to +540
   Calendar, full trust    6.75   9.75 1.00 / 1.00  49.3     13,067     +514    +469 to +559

Both forecasts make the plant worse, and the more accurate one is no better
than the other. If we had stopped at the forecast error, we would have put it
into use.

Why it got worse
----------------

We use the calendar forecast for one question at a time.

.. code-block:: text

                          Start Target       Trust  Lost  Cost/week  vs none          95% CI
     next drink only          6  10.75 1.00 / 0.00  48.0     12,602      +49      +16 to +82
     run length only        6.5     11 0.00 / 1.00  49.5     13,213     +661    +613 to +708

The damage comes from the **run length**. When Cola is expected to sell well,
the rule makes a longer run of Cola. Meanwhile the other four drinks run down.
A decision that is right for Cola is wrong for the plant, because they share
one line.

For choosing the next drink, the forecast makes little difference. When a drink
sells fast, its stock falls fast, so the old rule already notices. **The
stock is information too**, and much of the forecast repeats it.

Tune the trust
--------------

Instead of guessing how far to trust a forecast, we let the search decide. The
two trusts become decisions next to ``start`` and ``target``.

.. literalinclude:: ../../tutorial/bottling_forecast.py
   :pyobject: tune

.. code-block:: text

                          Start Target       Trust  Lost  Cost/week  vs none          95% CI
   Orders, tuned              7  12.75 0.40 / 0.10  43.9     12,631      +78     +49 to +108
   Calendar, tuned         6.75  11.25 0.25 / 0.20  43.8     12,441     -112     -142 to -82

Now the calendar forecast saves **€112 a week**. The policy moves only a
quarter of the way from mean demand towards the forecast.

The forecast from recent orders still doesn't pay. A trust of 0 was allowed
and would have been €78 cheaper, but the search didn't find it. Costs are
nearly flat around the best settings, and a search with four settings and 250
simulated quarters can miss by this much. Treat differences below about €100
as a tie, even when the confidence interval excludes zero. The interval
covers the luck in the final comparison, not the luck in the search.

This kind of policy is a simple form of a *cost function approximation*: we
adjust the numbers that go into a decision, and tune the adjustment on the real
objective. In :doc:`wind_battery` the decision itself comes from an optimization
problem.

.. note::

   The script stores the settings that the searches found, so it runs quickly.
   Add ``--tune`` to repeat the searches, which takes about five minutes.

What would a perfect forecast be worth?
---------------------------------------

Before we spend months on a better model, we can simulate one that is never
wrong. ``KnownDemand`` reads the true demand level for the next seven days.
No planner could do this, but it shows the most this policy could gain.

.. literalinclude:: ../../tutorial/bottling_forecast.py
   :pyobject: KnownDemand

.. figure:: ../static/bottling_forecast.svg
   :alt: At full trust both forecasts add about 500 euros a week. With tuned
         trust, recent orders add 78 euros, the calendar saves 112 and known
         demand saves 694.
   :width: 100%
   :figclass: forecast-plot

   Change in weekly cost against the rule without a forecast. Bars are 95%
   confidence intervals.

Knowing next week's demand would save about **€694 a week**, or 6% of the
cost. The regression captures €112 of it. So at most about €580 a week is left
for a better forecast in this policy.

In :doc:`tuning`, choosing the drinks by urgency saved €2,192 a week. The
plant gained more from a better decision rule than it could gain from a
perfect forecast.

What you learned
----------------

* A more accurate forecast can lead to worse decisions. Judge it by what it does
  to the objective.
* A forecast helps when it knows something the state doesn't show yet, such as
  a planned promotion.
* Tune how far the policy trusts a forecast, separately for each question it
  answers.
* Simulate a perfect forecast first. It limits what a better model can be worth.

Where next
----------

Even with perfect knowledge this policy only looks at days of cover, one drink
at a time. It never asks what the line will be doing next week if it makes
Cola now. The policy in :doc:`lookahead` does: it simulates the coming weeks before
each choice.

First, :doc:`wind_battery` leaves the plant for one chapter. There an optimizer
makes the decision, and we tune how far it trusts a forecast of the wind.

* :doc:`../guides/custom_sources` shows other ways to bring in a forecast.
* :doc:`rolling_forecast` updates a random forest from the latest orders.
