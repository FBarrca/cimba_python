.. _tut_13:

Forecasting afternoon parcel volume with scikit-learn
=====================================================

A depot can sort 140 parcels in the afternoon. At noon the supervisor
can book an extra sorter for €36, raising capacity to 180. A contractor
takes any remaining parcels for €4 each.

Suppose the forecast is 145 parcels. If exactly 145 arrive, sending five
to the contractor costs €20. Booking the sorter costs €36. But how often
will more than 145 arrive? We'll use past forecast errors to compare three
rules for booking the sorter.

.. rubric:: Key ideas

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Regression
     - A model that predicts a number, here the afternoon parcels from the
       morning count.
   * - Forecast error
     - The actual number minus the forecast. We measure it on days that weren't
       used for training.
   * - Break-even point
     - The forecast at which booking and not booking cost the same on average.

Run the example
---------------

The complete example is in
:download:`parcel_forecast.py <../../tutorial/parcel_forecast.py>`.
Install ``pycimba[sklearn]`` to run the script, or run it from the
repository root with

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.parcel_forecast

Fit the forecast
----------------

We have one row per day. The first column counts parcels received in
the morning and the second counts parcels received in the afternoon.
The figures are illustrative.

.. literalinclude:: ../../tutorial/parcel_forecast.py
   :language: python
   :start-at: import numpy
   :end-before: class Depot

We fit a linear regression on the first 12 days. For each of the next
12 days we give the model the morning count and subtract its forecast
from the actual afternoon count. An error of +8 means eight more parcels
arrived than we expected. Keeping those days out of training lets us
measure errors on days the model hasn't seen.

Make the decision at noon
-------------------------

.. literalinclude:: ../../tutorial/parcel_forecast.py
   :language: python
   :pyobject: Depot

The clock starts at 08:00. At noon we draw the morning count, assuming
each count from 80 to 135 is equally likely. The call
``self.forecast.predict(self.morning.next())`` passes that count to the
regression and returns a single prediction, just as
``model.predict([[count]])[0]`` does in Python.

The supervisor books the sorter if the prediction exceeds the threshold.
Only after that decision do we sample an error and add it to the forecast.
For example, with a forecast of 145 and a threshold of 150 we skip the
booking. If the sampled error is +8, we end up paying €52 for 13 parcels.

We assume the size and direction of the errors are similar on quiet and
busy days. With more data we could check this by plotting the errors
against morning volume.

Compare booking rules
---------------------

.. literalinclude:: ../../tutorial/parcel_forecast.py
   :language: python
   :start-at: THRESHOLDS
   :end-before: if __name__

Give the fitted estimator to ``cb.inputs.sklearn`` once when setting up the
experiment. The simulation workers evaluate it at noon in each trial. The default method is ``predict``.

The two tagged inputs give each threshold the same morning count and
the same forecast error within a replication. We can then compare the
cost of handling the same day's parcels under each rule.

.. code-block:: text

   Threshold   Booked   Overflow   Cost/day     95% CI
         130    51.5%       0.08      18.88   [18.53, 19.23]
         140    33.8%       0.64      14.74   [14.38, 15.09]
         150    15.7%       2.10      14.08   [13.62, 14.53]

Over 10,000 days the threshold of 150 has the lowest estimated mean
cost. It sends about two parcels a day to the contractor. The threshold
of 130 almost eliminates overflow, but we pay for an extra sorter on
more than half the days.

Why isn't 140 the best threshold, when that is how many parcels the depot can sort?
The sorter costs €36, as much as nine parcels sent to the contractor. So booking pays
only if we expect to send more than nine. We can check this with the 12 past errors.
At a forecast of 140, not booking costs €20 on average, because in some of these cases
more parcels arrive than expected. At 145 it costs €31. From about **147** it costs
more than the €36 for the sorter. Of our three thresholds, 150 is the closest to
that.

The intervals measure Monte Carlo uncertainty
in mean daily cost for this fitted model. They don't account for having
only 24 days of data.

In :doc:`delivery_classifier` we'll use a classifier to estimate the
probability of a failed delivery and sample the outcome at each stop.

For timings with 1, 8 and 16 workers, see the
:ref:`comparison with SimPy <sklearn-simpy-benchmark>`.
