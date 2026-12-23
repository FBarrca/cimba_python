5. Decide whether to pilot the rule
===================================

.. admonition:: Your task
   :class: chapter-goals

   Check the replay against the hidden requests. Measure the value
   of changing the rule and the extra cost of a service commitment.
   Decide what you would try in a real shop.

Open the answer key
-------------------

.. code-block:: console

   $ uv run --extra highs python -m tutorial.retail_replay --reveal

The ledger was generated with weekly demand averaging 20 units. Its
generator kept a second record of all requests. The fitting and tuning
functions only received the visible history or its fitted mean. Now we
can check a number that a real retailer seldom gets to see.

The old buyer spent €3,906 on holding, ordering and lost sales during the
held-out year. The proposed buyer would have spent €3,632 with the same
requests and transit times. That is a **€274 saving**. The fitted replay
estimated €243. A difference of €31 on one year is encouraging, but a
single successful reconstruction gives little information about other
products.

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: synthetic

Check a run of bad luck
-----------------------

In week 108 customers actually wanted 53 units. The old rule had 46.
The proposed rule had only 36. It had ordered more in week 105 and so
skipped week 107's order. It lost ten more sales in week 108.

**Try it.** Verify that week before looking at the totals.

.. code-block:: python

   import cimba as cb
   from tutorial.retail_history import OLD, TRAIN, history, synthetic
   from tutorial.retail_replay import replay, saving

   _, test = history()
   _, wanted = synthetic()
   orders = replay(test, [OLD, (50, 100)], cb.inputs.trace(wanted[TRAIN:]), capture=True)
   print(wanted[TRAIN + 3])
   print([orders.sales.trial(i, 0)[1][3] for i in (0, 1)])
   print(orders.cost.values[:, 0], saving(orders)[0])

The old and new rules lost seven and seventeen units respectively that
week. A cheaper year can include worse weeks. Before a pilot, identify
which shortages have consequences the €9 charge fails to capture.

Try 64 new years
----------------

Use a fresh seed and the synthetic generator's mean of 20. Begin each
independent year with 60 units and no open orders. All three rules see
the same requests and delays within a year.

.. list-table::
   :header-rows: 1
   :widths: 23 17 18 21 21

   * - Rule
     - Cost/year
     - Mean fill
     - Years at 98%
     - Regret/year
   * - Old 30 / 60
     - €3,813
     - 79.51%
     - 0 of 64
     - €1,765
   * - Cost 50 / 100
     - €3,364
     - 95.00%
     - 12 of 64
     - €1,316
   * - Service 70 / 120
     - €4,035
     - 98.67%
     - 47 of 64
     - €1,987

**What could we save?** Take the old cost minus the new cost in each
year, then average the 64 differences. The estimate is €449 per year,
with a paired 95% confidence interval of €346 to €552. This interval
measures simulation uncertainty about a mean under one demand model.
Part 4's range described missing requests in a particular year.

**What would perfect information buy?** After the buyers finish, solve
each year with all its requests and delays visible. The cheapest feasible
schedule averages €2,048. A rule's regret is its cost less that year's
minimum. The €1,316 gap for the cost winner includes advance knowledge
of delays and the ability to skip orders that would arrive after the
year ends. Budgeting that gap as a saving would be a mistake.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: audit_years

**What if 98% is compulsory?** Choosing the service rule instead of the
cost rule adds €671 per year, with a paired 95% interval of €602 to €741.
The service rule averages 98.67% but falls short in 17 of 64 years.
For an annual guarantee, agree on an acceptable risk of missing the
threshold and test that requirement directly.

What would you send the buyer?
------------------------------

.. admonition:: A possible recommendation
   :class: idea-to-keep

   Pilot the 50 / 100 rule on products with similar demand and no
   binding service commitment. The fitted replay puts the saving at
   €243 for the past year, but a lower estimate of missing demand
   reverses it. Record unsuccessful purchase attempts when shelves
   are empty. Keep the existing rule on a comparison group.

Before the first Monday, agree with finance on the shortage cost. Run
the proposal alongside current orders first. Log opening stock, receipts
due, the recommended cases, the buyer's actual cases and reasons for any
override. For example, a buyer who knows about a promotion may have
information absent from the model.

For a live comparison, randomly assign comparable products or independent
supplier groups to the two rules. Keep products that share an invoice
minimum or substitute for each other together. Decide in advance when
to stop for poor service and how to count outstanding orders at the end.
Compare total cost, fill, weeks empty and overrides across the groups.
Check whether customers had a way to register an unmet request.

Further experiments
-------------------

* :doc:`../../guides/inventory_benchmark` replaces stable demand with
  seasonality and compares the rule with rolling plans and lookahead.
  The guide works through the dynamic program used for hindsight.
* :doc:`../../guides/inventory_frontier` retunes at five shortage prices
  and plots stock against fill. Use it when finance disputes the €9.
* :doc:`../proving` develops the pilot design and monitoring plan.

In a real shop the hidden answer key does not exist. The most useful
result of the project may be knowing which missing observations can
change the buying decision.
