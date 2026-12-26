Evaluate the policies on paired weeks
======================================

Start with the three cost comparisons in :doc:`evidence`. The paper
compares alternative plans on the same stores. Follow that principle
here. Every policy sees identical store-hour volumes in each simulation
replication. Sharing a sequence of truck loads would be misleading
because each policy changes the intervals that trucks cover.

The results below are **simulations on five stores**. Only the daily
means and truck capacity come from the Albert Heijn problems. The
cost scale is specific to the benchmark geometry.

How much space should we reserve?
---------------------------------

Fit forecasts and scenario costs on 52 weeks (seed 10). Use 100 new
weeks (seed 11) to select a buffer. Both samples use the daily profile
from problem 1. Hire every overflow trip at 1.5 times the regular cost.

.. csv-table:: Validation means per week
   :header: "Buffer z", "Planned trips", "Planned cost", "Extra trips", "Total cost"

   0, 21, 8240.9, 2.67, 9774.6
   0.5, 22, 8275.1, 1.99, 9654.5
   1, 23, 8972.7, 1.48, 9961.8
   1.5, 27, 11116.4, 0.58, 11411.4
   2, 30, 11882.3, 0.24, 11993.3

Choose half a standard deviation. Choosing on spillovers alone would
have selected two. That would add eight planned trips a week.

Does pricing overflow help?
---------------------------

.. csv-table:: First test on 500 independent weeks (seed 12)
   :header: "Policy", "Planned trips", "Planned cost", "Extra trips", "Total cost"

   Fixed times, 24, 10869.6, 1.98, 12410.5
   Joint, 21, 8240.9, 2.81, 9854.0
   Buffered, 22, 8275.1, 2.08, 9655.8
   Scenario, 21, 8240.9, 2.51, 9586.1

The scenario plan and the joint plan have equal planned mileage.
They visit stores at different times. The scenario plan pays less
for exceptions even though it has more extra trips than the buffered
plan. The length of those trips matters.

.. code-block:: python

   from tutorial.albert_heijn import forecasts, plan, replay, weeks

   train, test = weeks(10, 52), weeks(12, 500)
   stats = forecasts(train)
   buffered = replay(plan(stats, 0.5), test)[1]
   scenario = replay(plan(stats, 0, scenarios=train), test)[1]
   delta = scenario - buffered
   print(delta.mean(), 1.96 * delta.std(ddof=1) / len(delta)**0.5)

The paired difference is −69.6 ± 85.4 cost units per week. The
approximate 95% interval includes zero. This first experiment alone
leaves considerable uncertainty over which policy is cheaper.

Check the result on fresh weeks
-------------------------------

Keep the same plans. Generate 3,000 new weeks for each published daily
profile using seeds 101, 102 and 103. Each row changes the six daily
means while retaining the same store weights, hourly shares and shock
model. The original paper supplies three weekly profiles, not 9,000
independent observations.

.. csv-table:: Simulated weekly cost with frozen decisions
   :header: "Profile", "Joint", "Buffered", "Scenario", "Scenario minus buffered (95%)"

   1, 9791.7, 9619.0, 9477.2, −141.9 ± 32.5
   2, 10011.2, 9804.9, 9619.8, −185.1 ± 33.3
   3, 9839.1, 9673.8, 9506.4, −167.4 ± 31.7

On these samples the scenario policy reduces cost by **1.5% to 1.9%**
relative to the tuned buffer. These pointwise intervals measure Monte
Carlo uncertainty conditional on one training set and one network.
They exclude uncertainty about the forecast model, training sample,
travel times and transfer to the original stores.

For the opening decision, the scenario plan **separates stores 0 and
3**. It sends a truck to store 0 on Friday morning and another on
Saturday afternoon. Store 3 receives its last visit on Saturday morning.
The saving above measures the whole schedule, not this one change.

When should we spend the standby allowance?
-------------------------------------------

Return to the buffered timetable to isolate dispatch. Compare thresholds
of 0, 200, 400 and 600 on the validation sample. Release the allowance
without a hurdle at the final slot. The middle two tie at 9406.46.
Select 200. The DLA uses training rollouts only. Stress the choices
by increasing the log standard deviation of the daily multiplier from
0.20 to 0.35 (seed 13, 500 weeks).

.. csv-table:: Simulated weekly cost on the buffered timetable
   :header: "Dispatch rule", "Test", "Higher volatility"

   Hire all, 9655.78, 10121.09
   Greedy, 9453.34, 9909.72
   Tuned CFA, 9416.89, 9862.04
   DLA, 9420.12, 9865.94

The tuned rule saves 238.89 against hiring every spill and 36.45
against greedy dispatch in the base sample. Its advantage over DLA
is small. A weekly reservation fee above 238.89 would erase its
estimated benefit over hiring. All orders ship under every rule, so
these results cannot establish an improvement in shelf availability.

What did Albert Heijn achieve?
------------------------------

In `section 7 of the paper <https://pubsonline.informs.org/doi/pdf/10.1287/opre.1040.0150>`_,
Gaur and Fisher report about **4% first-year transportation cost savings**.
The **12%–20%** figure was an expectation as more stores changed delivery
times. These implementation numbers answer a different question from
the computational comparison of A and E.

A direct improvement claim would require the original store files,
matching travel and labor costs, feasibility checks and comparison
with E on the same three weeks. Before a field trial, check delivery
windows, driver hours and depot loading peaks. Record rejected
appointments, missed windows and actual overflow invoices.

**Exercise.** Lower ``PREMIUM`` towards one and rerun validation.
Does the same buffer win? What happens to the value of standby when
the two rates coincide?

Finish with :doc:`contracts` to choose how much standby capacity to buy.
