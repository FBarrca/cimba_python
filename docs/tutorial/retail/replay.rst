2. Would another buying rule have worked?
==========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Could the shop have saved money by ordering earlier last year?

   **You will learn to**

   * replace the recorded orders with a rule that makes its own decisions
   * generate requests that agree with the sales ledger
   * inspect one simulated week to explain a change in cost

   **Builds on** :doc:`history` and :doc:`../tuning`.

In week 113 the shop had three units and sold all three. Suppose
we had put 73 on the shelf. How many would we have sold?

If we replay three requests, we've answered the question before
running the experiment. Let's try that first. It will show us exactly
where our check from :doc:`history` stops working.

Run :download:`tutorial/retail_replay.py <../../../tutorial/retail_replay.py>`
from the repository root.

.. code-block:: console

   $ uv run --extra highs --extra stats python -m tutorial.retail_replay

Change the buyer
----------------

The current buyer orders when the **inventory position** falls below
30 units and aims for 60. The position is stock on the shelf plus
units already due. If the position is exactly 30, the buyer waits.
An order must be a whole number of cases of ten, up to eight cases.

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: order

Each week costs €1 per leftover unit and €9 per lost unit. Placing an
order adds €60, whatever the number of cases. To spread the fee we
might order more at a time. To avoid a shortage while waiting for
delivery we might order earlier.

Using the fitted demand from the first two years, we tried the
current rule and 24 alternatives on 256 simulated years. The cheapest
on that grid was **50 / 100**. Keep the two rules fixed for the test
year. The :download:`policy script <../../../tutorial/retail_policy.py>`
contains the grid search if you want to repeat it separately.

In the shop we built last time, ``rule.cases`` read the recorded
order. Replace ``RecordedOrders`` with this buyer. Its second parameter
is the gap from trigger to target. For 50 / 100 the gap is 50.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: Rule

Start both buyers on the same Monday
-------------------------------------

Here is the start of the test year. The first 104 weeks are behind us.

.. literalinclude:: ../../../tutorial/data/retail.csv
   :language: text
   :lines: 1,106-109

Both buyers have 15 units on hand and nothing due. To reach 60 the
first buyer needs 45 units and orders five cases. To reach 100 the
second buyer needs 85 units, so the eight-case limit binds. Both sell
13. The next Monday one opens with 52 and the other with 82.

**Use the ledger's opening stock once.** Reading 52 from the ledger
again would erase the first decision. Each shop must carry forward
its own stock and pending shipments.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: replay

The supplier takes one or two weeks. In our synthetic data ``lead``
records how long delivery would take on **every** order date, even if
the old buyer placed no order. A real order log may lack those dates.
You'd need a supplier calendar or a model of delivery delays to compare
buyers who order on different Mondays.

The sweep runs both buyers on each calendar. The shop consumes one
request count and one delay every week. Skipping an order doesn't
shift the next delay to a different week.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: run

A backtest that passes its checks and still misleads
-----------------------------------------------------

First make the old buyer decide for itself. Feed it past sales and
the shipping calendar. Check every order and sale against the ledger.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: check_incumbent

The checks pass. On new calendars drawn from the fitted model, the
old buyer also ends a plausible number of weeks empty. Now run the
two buyers with recorded sales as their requests.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: check_baseline

.. code-block:: text

   Current (30, 60), proposed (50, 100)
   Old rule: 15 weeks empty, simulated 5th to 95th percentiles 13 to 23
   Using sales as demand: -€1,090

The proposed buyer appears to **lose €1,090**. In week 113 it pays
to carry the extra stock. The input caps its sales at three because
the old buyer ran out at three. We've charged the buyer for protecting
against shortages while removing the requests it could have served.

Keep what we know and draw the rest
-----------------------------------

If the old shop had stock left, keep the exact sales count. If it
sold the last of three units, draw from the fitted distribution
conditional on at least three requests. If it opened empty, draw
from the whole distribution.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: completions

``cb.inputs.generated`` calls ``draw`` with a random stream supplied by
PyCimba. Each draw fills in one possible year. Both buyers get that
same year. With ``record=True`` we can recover it later.

.. admonition:: Under the hood

   For a sellout at three, ``sf(2)`` gives the probability of at least
   three requests. The code draws a probability within that upper tail
   and uses the inverse survival function, ``isf``, to turn it into a
   count. The buyer only sees stock and pending deliveries when deciding.
   The completed requests are used to score the decision.

For each column subtract the second buyer's annual cost from the
first buyer's. A positive number favors 50 / 100.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: saving

The script tries three assumptions about missing requests. Each
uses 512 draws. Start with the middle one, the mean from the fit.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: stress

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: compare_replays

.. code-block:: text

   Mean 21.29: saving €243, middle 90% -€221 to €766

The estimate has changed sign. Can we point to a week where the
extra stock paid for itself?

Inspect one reconstruction
--------------------------

Take the recorded demand from column zero and rerun just that year
with weekly capture enabled. The assertion checks that both annual
costs match the original column exactly.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: inspect_path

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: show_weekly_orders

.. code-block:: text

   Week  Wanted   Old stock/cases/sold   New stock/cases/sold
    105      13     15      5     13     15      8     13
    106      26     52      0     26     82      0     26
    107      20     26      4     20     56      0     20
    108      53     46      0     46     36      7     36
    109       8      0      6      0      0      0      0
    110      15     60      0     15     70      0     15
    111      14     45      0     14     55      0     14
    112      28     31      0     28     41      6     28
    113      27      3      6      3     73      0     27
    114      43     60      0     43     46      6     43

* **Week 108.** The new buyer ordered more in week 105 and so skipped
  the order in week 107. It now has ten fewer units, and loses ten
  more sales. Today's order arrives too late to help.
* **Week 113.** The six cases ordered the week before have arrived.
  On this draw the new buyer sells 24 extra units, avoiding €216 of
  lost sales. It also finishes with 46 units left, costing €46 to hold.

**Try it.** Change the default ``draw`` in ``show_weekly_orders`` to 3.
Which requests can change? Check the first three weeks against the
ledger before looking at week 113.

What would change your mind?
----------------------------

Keep the rules fixed. Try means 20% below and above the fitted mean
when filling in the requests that sales couldn't reveal.

.. figure:: ../../static/retail_replay.svg
   :alt: Sales alone suggest a loss of €1,090. At low, fitted and high demand
         the proposed rule saves minus €30, €243 and €505 respectively.
   :width: 100%
   :figclass: forecast-plot

   Each dot shows the mean saving for 50 / 100. The bars span the
   middle 90% of 512 possible versions of the same year.

At the lower mean the proposed buyer loses €30 on average. At the
higher mean it saves €505. All three experiments reproduce every
observed sale for the old buyer. Running more replications can refine
each estimate. It can't tell us which unseen requests actually occurred.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Replay the circumstances the buyers shared. Let each buyer's
   decisions determine what its shop could sell.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Conditional demand
     - Requests drawn subject to what the old shop had and sold.
   * - Realization
     - The particular input values drawn in one replication.

What you learned
----------------

* Replace the buyer while keeping the same weekly process.
* Combine a fixed supplier trace with generated requests.
* Retrieve a recorded input to explain one order and check its cost.

Where next
----------

Write down which rule you would take to a pilot and what you would
measure. In :doc:`decision` we open the answer key and test the
same method on 100 more histories of this shop.
