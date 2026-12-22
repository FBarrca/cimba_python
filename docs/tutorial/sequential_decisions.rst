15. Think in sequential decisions
=================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** What makes some decisions different from others, and what do we
   look for when we want to make them well?

   **You will learn to**

   * recognize a sequential decision
   * explain why the best plan can lose to a simple rule
   * name the four ways to make such a decision

   **Builds on** :doc:`forecasting`, for the warehouse. You can follow the ideas without
   the code.

Some decisions you make once: where to build a factory, which van to buy. Most decisions at
work aren't like that. You order stock on Monday, and again next Monday. You choose the
next job for a machine, and an hour later you choose again.

There is a pattern in them. **You decide, something happens that you didn't know, and then
you decide again, from wherever that left you.** These are *sequential decisions*. This
section of the book is about making them well.

You have already made one
-------------------------

In :doc:`forecasting` a warehouse starts the month with 100 cases. A truck comes every
Thursday. On Monday or Tuesday evening the warehouse may pay €60 to bring one pallet of 30
cases forward. Customers order about 32 cases a day, but some days it's 18 and some days
it's 45.

Here is the first week of one simulated month:

.. list-table::
   :header-rows: 1
   :widths: 16 16 18 50
   :class: input-choices

   * - Evening
     - Orders
     - Cases left
     - What do we do?
   * - Monday
     - 32
     - 68
     - Plenty left. Wait.
   * - Tuesday
     - 41
     - 27
     - One more day until the truck, and demand is about 32. Bring the pallet forward.
   * - Wednesday
     - 34
     - 23
     - The pallet came this morning. Without it, we would have lost seven cases of sales.

On Monday nobody could know that Tuesday would bring 41 orders. In another month Tuesday
brings 15, and the pallet can stay where it is. **The right choice depends on what has
happened so far.**

And each choice has a consequence for later. A pallet that comes early isn't on Thursday's
truck. Sales that are lost on Wednesday don't come back.

.. figure:: ../static/decision_loop.svg
   :alt: A circle of four steps. Look at the state, decide, learn something new, and
         the system changes. Then it starts again.
   :width: 100%
   :figclass: forecast-plot

   Every sequential decision goes round this loop. The costs add up along the way, so
   we judge the whole journey and not one step.

Not every repeated decision is sequential. The depot in :doc:`parcel_forecast` decides at
noon whether to book an extra sorter. Tomorrow it starts fresh, whatever it did today.
You can look at each day on its own. In the warehouse you can't, because today's stock is
tomorrow's starting point. Ask yourself: *does my choice today change what I can do
tomorrow?* If it does, this section is for you.

A plan or a policy?
-------------------

Suppose your manager asks for a plan: *for the next four weeks, on which days do we bring
a pallet forward?* Each week we can choose Monday, Tuesday or not at all. That makes 3 × 3
× 3 × 3 = 81 possible plans.

81 is few enough to try them all. The script :download:`tutorial/plan_or_policy.py
<../../tutorial/plan_or_policy.py>` runs each plan through the same 10,000 months. It then
does the same with a rule of one line: *bring the pallet forward if fewer than 40 cases are
left.*

.. code-block:: console

   $ uv run python -m tutorial.plan_or_policy

.. code-block:: text

                                     Expedited  Stockout     Cost
   No expediting (- - - -)                0.00     51.8%   981.92
   Best plan (- - - Tue)                  1.00     49.6%   922.63
   Policy (stock below 40)                1.61     27.1%   852.58
   Policy minus best plan  -70.04 euros (95% CI [-73.13, -66.96])

(Chapter 7 ran the rule on 100,000 months, so its cost there differs by a few euros.)

Compare the best plan with the policy. We checked *every possible plan* and took the best one. The rule still
costs **€70 a month less** and runs out of stock in 27% of the months instead of 50%.

The plan isn't badly made. No fixed plan does better on these months, because a plan has to choose before it
knows anything. The rule waits and looks. This picture shows what it did in eight of the
months:

.. figure:: ../static/plan_or_policy.svg
   :alt: Eight months of four weeks. The best plan expedites on Tuesday of week 4 in every
         month. The policy expedites in different weeks in each month, and in some months
         not at all.
   :width: 100%
   :figclass: forecast-plot

   Each row is a month. The plan does the same in all of them. The policy pays for a
   pallet only when the stock is low.

In three months out of ten the rule never pays for a pallet. In two out of ten it pays every
single week. It is one rule, but it makes different decisions, because the months are
different.

A rule like this is called a **policy**: it turns what you know now into a decision.

   *A plan says what to do on Tuesday. A policy says how to decide on Tuesday.*

That changes what we search for. Not the best decision, but the best **way of deciding**.
This is what **sequential decision analytics** is about.

.. note::

   Plans are still useful. Suppliers and drivers need to know what is coming. But if you
   make a new plan every Monday from the latest stock, then *that habit* is your
   policy, and you can test it like any other.

How do you find a good policy?
------------------------------

You can't judge a policy by one decision, or by one month. A good policy can have a bad
month, and a bad one can be lucky. You need to know how it does over many months that could
happen.

That is why this section needs the first one:

1. **Copy the system** in a simulation: what you know, what you can do, what may happen.
2. **Write down a policy**, any policy.
3. **Run it** through thousands of possible futures and add up what it costs.
4. **Try a better one** on the same futures, and compare.

Forecasts and optimizers have a place here too, but it is a different place than you may
expect. A forecast doesn't decide anything. It is one of the things that a policy may
look at. An optimizer can be *part* of a policy, or it can search for the policy's best
settings. The policy comes first, and these tools serve it.

Four ways to decide
-------------------

How could you decide on Tuesday evening? Warren Powell, who developed this framework, sorted
the possible answers into four groups. Every policy that you will ever meet is one of these,
or a mix of them.

.. list-table::
   :header-rows: 1
   :widths: 26 44 30
   :class: input-choices

   * - Way to decide
     - In the warehouse
     - Where you learn it
   * - **Follow a rule**
     - "Fewer than 40 cases? Bring the pallet forward."
     - :doc:`tuning`, :doc:`forecast_policy`
   * - **Optimize, with a safety margin**
     - Calculate the cheapest choice as if you knew the demand, but count on more orders
       than the forecast says.
     - :doc:`wind_battery`
   * - **Look ahead**
     - Imagine many possible Wednesdays for each choice. Take the choice that costs
       least on average.
     - :doc:`lookahead`
   * - **Learn what a situation is worth**
     - Learn from experience what it costs to go into Wednesday with 27 cases. Pick the
       choice that leads to the better situation.
     - :doc:`learned_value`

The first two are simple decisions with numbers that you tune. The last two think about the
consequences: one calculates them on the spot, the other remembers them.

None of the four is always best. A rule is easy to explain and hard to beat when life is
simple. Looking ahead pays when one choice gets in the way of another. So we try them in
order, from simple to clever, and each has to prove that it is worth the extra effort.

All four can also be used to *learn*. If you don't know how well an option works, a good policy
sometimes tries it to find out. :doc:`learning` shows how.

The Powell names for the four are *policy function approximation* (PFA), *cost function
approximation* (CFA), *direct lookahead* (DLA) and *value function approximation* (VFA). You
will see these names in books and papers. The ideas matter more than the names.

Why we need a harder example
----------------------------

For the warehouse, "fewer than 40 cases" is nearly all there is to say. Real operations are
rarely that kind. Products share a machine. Making one means not making another. A
delay on Monday causes a shortage on Friday, of something else.

So in the next chapter we move to a plant with five drinks and one bottling line. There
we follow a plan that is perfect on paper, and watch it fail.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Don't look for the best decision. Look for the best way of deciding.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Sequential decision
     - A decision that comes back again and again, where each choice changes what you can
       do next.
   * - State
     - Everything you know now that matters for the decision, such as the stock and the day
       of the week.
   * - Plan
     - A list of decisions that you make in advance.
   * - Policy
     - A rule that turns what you know now into a decision.
   * - Sequential decision analytics
     - Finding a good policy by describing the problem, trying policies on many possible
       futures, and comparing them.

What you learned
----------------

* A decision is sequential when today's choice changes what you can do tomorrow.
* A plan chooses before it knows. A policy looks first. That is why a simple policy
  can beat the best of all plans.
* So search for the best way of deciding, not for the best decision.
* Judge a policy over many possible futures. One good month proves nothing.
* There are four ways to decide: follow a rule, optimize with a margin, look ahead, or
  learn what a situation is worth. Start with the simple ones.

Where next
----------

:doc:`averages` introduces the bottling plant, and shows how badly a good plan can fail when
nobody looks at the stock.
