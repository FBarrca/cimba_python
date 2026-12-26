Forecast the load between visits
=================================

A daily total cannot tell the planner how much to send on Friday
afternoon. If the next truck comes Saturday afternoon, the current
load covers Friday afternoon and Saturday morning, slots 9 and 10.
Waiting until Monday adds slot 11.

Generate a history
------------------

.. literalinclude:: ../../../tutorial/albert_heijn_data.py
   :pyobject: weeks

The weekday values are the published means for problem 1 by default.
The twelve assumed hourly shares sum to one. Each simulated day gets a shared lognormal multiplier with
mean one. Conditional on it, store-hour counts are independent Poisson
draws. A busy day tends to affect both stores on a truck. The parameter
0.20 is the standard deviation on the log scale. The hourly shape and shock model are assumptions.
The generator does not reproduce the observed extremes across 207 stores.

Fit a separate mean for each store and trading hour from 52 weeks.
On 500 independent test weeks, the root mean squared error is 1.068
containers per store-hour. A flat forecast using each store's overall
mean scores 1.132. This comparison checks the value of the weekly
pattern built into the generator. It says little about the cost of a
particular timetable.

Estimate route uncertainty
--------------------------

For each proposed group, start and duration, sum the corresponding
orders **within each historical week**. Now compute the sample mean
and sample standard deviation of those 52 totals. Summing first keeps
the covariance between stores and hours. Adding individual variances
would miss the effect of the common daily shock.

.. code-block:: python

   from tutorial.albert_heijn import forecasts, weeks

   stats = forecasts(weeks(10, 52))
   mean, sd = stats[0, 3][9, 1]  # duration two uses column one
   print(round(float(mean), 2), round(float(sd), 2))  # 24.25 6.01

The planner accepts a route when its mean plus ``z`` times its standard
deviation fits in 26. Section 5 describes reserving space in proportion
to demand uncertainty. Here ``z`` is a tuning parameter. We make no
distributional promise about the probability of a spillover.

.. csv-table:: Stores 0 and 3 together, alternative two-slot intervals
   :header: "Start", "Mean", "Standard deviation", "Fits with z = 1?"

   Monday morning, 15.83, 5.17, Yes
   Tuesday afternoon, 15.04, 4.48, Yes
   Thursday morning, 22.12, 5.84, No
   Friday afternoon, 24.25, 6.01, No

Friday's expected headroom is only 1.75 containers. With one standard
deviation reserved, the planning requirement rises to 30.26. This
rules out one departure interval. The pair may still work on a
different timetable.

**Try it.** Inspect ``stats[0, 3][9]``. Which durations pass
the same test? First solve :doc:`shipments` for one interval. Then choose
the timetable for the rest of the week.
