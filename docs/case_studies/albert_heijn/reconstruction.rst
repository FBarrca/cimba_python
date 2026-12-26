What can we recover about 207 stores?
======================================

Which stores should get a second appointment on busy days? Table 1 in
`Gaur and Fisher (2004) <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_
reports three numbers per trading day for each problem. We know the
average, minimum and maximum demand. We cannot tell whether the busiest
store on Monday was also busy on Saturday.

Download the :download:`synthetic daily volumes <../../../tutorial/albert_heijn_synthetic.csv>`
or run the :download:`generator <../../../tutorial/albert_heijn_reconstruction.py>`
from the repository root.

.. code-block:: bash

   python -m tutorial.albert_heijn_reconstruction --export tutorial/albert_heijn_synthetic.csv

Each scenario has 207 store labels in each of the three problems. The
six daily columns are roll-container equivalents. Store labels are
invented. Treat each problem as a separate week without assuming the
weeks were consecutive.

Match the published numbers
----------------------------

For each day, place 207 ranks evenly between zero and one. Raise them
to a common positive power and scale the result between the published
minimum and maximum. Increase the power if the mean is too high and
decrease it if the mean is too low. This gives one possible distribution.
The paper does not specify the shape.

Use the displayed mean as the target even though it may have been
rounded. Work in hundredths of a container because forecasts may
represent fractional volumes. Round down, then distribute the missing
hundredths to the largest fractional remainders without moving the
endpoints. This preserves the total exactly.

Now give the same daily values to different stores.

* **Persistent.** Draw one standard normal size score per store. Each
  day add independent normal noise with standard deviation 0.35 and
  assign the highest volumes to the highest scores. These parameters
  are assumptions.
* **Shuffled.** Randomly permute the same volumes each day. The
  assignment carries no deliberate link between days.

.. code-block:: python

   import numpy as np
   from tutorial.albert_heijn_reconstruction import panels
   from tutorial.albert_heijn_paper import MEANS, MINIMA, PEAKS, STORES

   for data in panels().values():
       assert data.shape == (3, 6, 207)
       np.testing.assert_array_equal(data.min(axis=2), 100 * MINIMA)
       np.testing.assert_array_equal(data.max(axis=2), 100 * PEAKS)
       np.testing.assert_array_equal(data.sum(axis=2), STORES * np.rint(100 * MEANS))

Test a decision that needs store identities
--------------------------------------------

Suppose a planner flags stores for review whenever one day's demand
exceeds 26 containers. With one day's cover per truck, these stores
would need additional capacity. Actual delivery requirements depend
on visit times and stock carried across days.

.. csv-table:: Distinct stores flagged in the synthetic weeks, seed 207
   :header: "Problem", "Persistent", "Shuffled"

   1, 72, 135
   2, 71, 129
   3, 66, 136

Both scenarios have exactly the same number of flagged stores on
each individual day. The weekly counts differ because the same stores
appear repeatedly in one scenario. The figures illustrate two possible
outcomes. They are neither bounds nor estimates of historical counts.

**Try it.** Pair the smallest Monday store with the largest, continue
inward, and leave the middle store on its own. Freeze these 103 pairs.
The generator counts how many of the 515 Tuesday–Saturday pair-days
exceed one truck. Change the seed in ``panels`` and repeat. This checks
loads only. It says nothing about whether the stores are near each other.

The original hourly profiles, geography, travel matrices and delivery
constraints remain unknown. The five-store routing exercises use their
own explicit network. Do not feed the synthetic labels into that
network or compare the result with historical solution E. Continue to
:doc:`forecast` to see why delivery time matters.
