1. What did customers really want?
==================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** If the shop sold everything, how much could it have sold?

   **You will learn to**

   * reproduce stock movements from three recorded inputs
   * spot the weeks when sales give only a lower bound on requests
   * estimate demand without discarding the busiest weeks

   **Builds on** :doc:`../inventory` and :doc:`../forecast_policy`.

Week 3 ends with 16 units sold. Week 4 ends with zero. Before you
decide whether demand collapsed, read the first five rows of the
:download:`ledger <../../../tutorial/data/retail.csv>`.

.. literalinclude:: ../../../tutorial/data/retail.csv
   :language: text
   :lines: 1-6

The shop opened week 3 with 16 units. The buyer ordered five cases
of ten. The shipment took two weeks. In week 4 those 50 units were
still due. They arrived in week 5.

In week 3 customers asked for **at least 16** units. In week 4 any
number of requests would have produced zero sales. That zero tells
us something about the delivery and nothing about demand.

Follow section 1 in :download:`retail.ipynb <../../../tutorial/retail.ipynb>`
or run this chapter of :download:`retail.py <../../../tutorial/retail.py>`
from the repository root.

.. code-block:: console

   $ uv run --extra highs --extra stats python -m tutorial.retail history

Rebuild the shelf before estimating demand
------------------------------------------

We need to know how much stock was available when customers arrived.
A delivery booked one week early can turn a sellout into what looks
like a quiet week. Let's see whether the orders, sales and transit
times reproduce the stock columns.

Every Monday the shop receives shipments, then the buyer decides how
many cases to order. The buyer knows the units on hand and the units
already due next Monday. Customers come next. Those who can't buy
immediately leave. Only the order is in cases. All stock and sales
columns are in units.

For now the buyer simply reads the next entry from the order book.
Later we'll swap in a buyer that decides for itself.

.. literalinclude:: ../../../tutorial/retail.py
   :start-at: class Buyer
   :end-before: class Shop

Both buyers will use this shop. Notice where ``rule.cases`` appears
relative to ``wanted.next()`` and ``late.next()``. Could a buyer using
that interface see the coming week's requests?

.. literalinclude:: ../../../tutorial/retail.py
   :pyobject: Shop

The shared ``advance`` function sells from available stock and works
out what will arrive by the next review. We record today's opening
stock before that call and the units left after sales. A call to
``cb.hold(1.0)`` takes us to the next Monday.

What should we feed into ``wanted``? For this check we can use
sales. If there was stock left, sales equal requests. If the shelf
was empty, any larger request would still have left it empty.
That makes sales sufficient to reproduce physical stock movements.
We can't yet use the resulting lost-sale costs or fill rates.

.. literalinclude:: ../../../tutorial/retail.py
   :pyobject: replay_orders

Inspect the delayed shipment
-----------------------------

A ``cb.Dataset`` records several observations in a single run.
``capture()`` keeps them. For the first configuration and first trial,
``.trial(0, 0)[1]`` gives the recorded values in order.

.. literalinclude:: ../../../tutorial/retail.py
   :pyobject: first_deliveries

.. code-block:: text

   Monday stock: [60, 49, 16, 0, 50]
   Pending:      [0, 0, 0, 50, 0]
   Received:     [0, 0, 0, 0, 50]

The fourth and fifth entries show the same shipment a week apart.
Counting it as available in week 4 would let the shop sell goods
it hadn't received. The script checks receipts, opening stock,
pending units and closing stock against all 156 rows.

.. literalinclude:: ../../../tutorial/retail.py
   :pyobject: history

The split comes after the accounting check. The first 104 weeks
will guide our decisions. The last 52 are the year we want to explain.

**Try it.** In ``first_deliveries``, copy the first five rows and
change the third row's ``lead`` to 1. Pass the copy to ``replay_orders``.
When do the 50 units arrive now? Pass the same copy to ``audit``.
It should report the first disagreement in week 4.

What a sellout tells us
-----------------------

Imagine three weeks with sales of 2, 4 and 6. If we had eight units
each week, we saw every request. Our estimate of the mean is four.
What if we add a week with an empty shelf? What if the third week
started with only six units?

.. literalinclude:: ../../../tutorial/retail.py
   :pyobject: small_histories

.. code-block:: text

   All requests observed:      4.0
   Add a week with no stock:   4.0
   Sell out in the third week: 4.78

The extra week changes nothing. Selling the last unit in the third
week changes the estimate, even though we sold the same six units.
We now know only that requests reached six. This is **right censoring**.

.. admonition:: Under the hood

   Suppose weekly requests are independent negative binomial counts.
   We fix the shape at four, as if we knew it from similar products.
   The mean is the number we want to fit. A proposed mean gets credit
   for the probability of exactly 33 in week 2, at least 16 in week 3
   and at least zero in week 4. The last probability is always one.

   SciPy's ``sf(15)`` includes 16 because it gives the probability of a
   value strictly above 15. We add log probabilities and minimize the
   negative sum. Searching on a log scale keeps the mean positive.

   .. literalinclude:: ../../../tutorial/retail.py
      :pyobject: fit_mean

Here is the result on the shop's first two years.

.. code-block:: text

   Checked 156 weeks, reserved 52 for replay
   Sold out in 34 of 104 training weeks
   Mean sales 16.49, fitted weekly demand 21.29

The gap of 4.80 units is an estimate. A promotion that both raises
demand and changes the buyer's orders could make one distribution
for all weeks misleading. In that case include the promotion calendar
in the fit. Here the synthetic shop has no promotions.

.. admonition:: The idea to keep
   :class: idea-to-keep

   An empty shelf can explain a zero in the sales column. Reconstruct
   what the shop had available before fitting what customers wanted.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Trace
     - A fixed sequence of values consumed by a process.
   * - Right censoring
     - You know a count reached a limit. You cannot see how far it went beyond it.

What you learned
----------------

* Feed recorded orders, sales and delays to one PyCimba shop.
* Check each stock movement against the ledger with a captured dataset.
* Use the probability of reaching the stock limit when the shop sells out.

Where next
----------

In :doc:`replay`, another buyer brings more stock into the shop.
Can we still put sales into ``wanted`` if we want to judge that buyer?
