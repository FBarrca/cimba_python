Calibrate the network before comparing policies
================================================

Could a low bill simply mean that the model puts stores too close to
the depot? Check the historical plans first. A useful reconstruction
should produce plausible kilometres, minutes and trip counts, even
when we do not fit them all.

Run the :download:`calibration experiment <../../../tutorial/albert_heijn_calibration.py>`
or inspect its :download:`24 comparisons <../../../tutorial/albert_heijn_calibrated.csv>`.

.. code-block:: bash

   uv run --extra optimize python -m tutorial.albert_heijn_calibration --export calibrated.csv

Choose targets before fitting
-----------------------------

In `Table 2 of Gaur and Fisher <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_,
solution D jointly optimizes visit times and routes with at most two
stores per group. That makes it a closer match to our two-store
optimizer than the company's original plan A.

Use only **D's combined kilometres and minutes for problems 1 and 2**
to fit two parameters on the persistent demand panel. Leave D's third
problem, the shuffled assignments, all trip counts and the E plans
out of the fit. This is a retrospective check. We have already seen
the paper, and the inputs for each problem use its Table 1 demand
summaries. The withheld observations are planning outcomes.

Start with the regional layout, a 65 km disk, 1.2 road detour factor
and fixed store locations. Keep the two daily appointment slots,
afternoon eligibility, four-nearest-neighbour pair candidates and
the hourly order model described in :doc:`scale`. Hold the cost rates
at 0.60 per kilometre and 50 per hour. Fitting the rates using only
A through D from the first two problems also gives these rounded values.

#. **Distance.** Solve both weeks, then multiply all road distances
   by the ratio of published to modelled total kilometres. Reoptimize
   after each change because the cheaper grouping can change. Stop
   when the relative mismatch is below 0.01%.
#. **Handling.** Subtract driving time, 35 minutes per trip and 20
   minutes per stop from the published total minutes. Divide the
   remainder by the forecast containers in those two weeks. Every
   policy ships every unit exactly once, so this extra time changes
   the bill but cannot change the cheapest plan for a given week.

.. literalinclude:: ../../../tutorial/albert_heijn_calibration.py
   :pyobject: fit

The fitted distance multiplier is **0.80827** and the residual time
is **4.529 minutes per container**. These effective parameters can
absorb errors in speed, geography and service assumptions. They are
not measurements of the retailer's actual operations.

Check the frozen network
------------------------

The mean-based planner yields the following results on the persistent
panel. A and B here would answer a different question because their
appointments are fixed. We focus on D and E.

.. csv-table:: Published and reconstructed planned costs
   :header: "Policy", "Problem", "Use", "Paper", "Model", "Error", "Trips, paper / model"

   D, 1, Fit, 208323, 209575, +0.60%, 763 / 778
   D, 2, Fit, 214054, 212802, −0.58%, 784 / 791
   D, 3, Check, 209983, 211285, +0.62%, 767 / 784
   E, 1, Check, 200464, 202983, +1.26%, 704 / 731
   E, 2, Check, 205939, 205950, +0.01%, 727 / 743
   E, 3, Check, 202440, 203849, +0.70%, 708 / 733

To approximate E, allow each store to form triples with any two of
its three nearest neighbours. Try all stop orders. Keep the original
pairs and singles, and solve the set partition again. The paper
permits larger groups. The restricted candidate list is one possible
reason the reconstruction needs more trips.

.. figure:: calibration.svg
   :alt: All six E comparisons overpredict trip count, with smaller errors in planned cost.

   Each row compares a reconstructed plan with the corresponding
   published problem. Positive errors mean the model predicts more.

Across both panels, E's mean absolute percentage error is **1.00% for
planned cost**. The model averages **734.5 trips compared with 713**
in the paper. For persistent problem 3, the reconstructed plan travels
60,907 km in 200,766 minutes versus 60,667 km in 199,248 minutes.
Matching aggregate cost does not recover the original routes.

Only then change the policy
---------------------------

Hold the fitted network, candidate tours, forecasts and order samples
fixed. Replace the mean-based planning objective with regular cost plus
mean hiring cost on 100 training scenarios. Replay both schedules in
PyCimba on the same 100 independent test weeks per case. Add the fitted
handling term once per actual container, regardless of which truck
carries it. No standby discount applies.

.. csv-table:: Simulated weekly costs with triples allowed, averaged over both panels
   :header: "Planner", "Regular plan", "Test cost including overflow", "Planned trips"

   Mean, 204827, 231409, 734.5
   Scenario, 209404, 226580, 752.3

The scenario plan commits more trucks but saves **4,829 units per
week (2.09%)** after overflow. All six paired comparisons favour it.
For example, on persistent problem 3 the difference is −4,175 with
a 95% Monte Carlo half-width of 594. These intervals condition on the
chosen network and forecasts. The paper provides no matched cost of
hired overflow on these orders. The 2.09% is a comparison between
two simulated policies, not an improvement over published solution E.

Next, :doc:`scale` varies the geography and tests which conclusions
survive when we remove the calibration.
