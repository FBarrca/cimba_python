23. Learn while you decide
==========================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** How do you choose when only trying can tell you what works?

   **You will learn to**

   * keep track of what you believe, and how sure you are
   * decide when an uncertain option is worth a try
   * see why learning needs time to pay off

   **Builds on** :doc:`forecast_policy`, for the promotions.

So far, every policy knew how the plant works. Demand was uncertain, but we knew *how* uncertain.
Often you don't know even that. You have a new supplier, a new product or a new price, and no
data about it. The only way to get data is to try it, and a try can cost money.

Our plant has such a decision too. In :doc:`forecast_policy` marketing had already planned the
promotions, and each one doubled demand for a week. The calendar stays as it was. But now we look
at what marketing decides: **which campaign to run.** There are four:

* The **familiar** campaign doubles demand. It has run for years, so we know this well.
* Campaigns **A, B and C** are new. The agency's other clients saw demand rise to about 1.8 times
  normal, but it varied a lot: usually between 1.3 and 2.3.

On average the new ones are *worse*. Should we ever use them?

The script is :download:`tutorial/bottling_learning.py <../../tutorial/bottling_learning.py>`. The
numbers are made up, as before. It takes about a minute and needs the ``sklearn`` extra.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_learning

The best guess never learns
---------------------------

The obvious policy is to take the campaign with the best expected effect. That is the familiar
one, with 2.0 against 1.8. So we run it. Next time we have learned nothing about the others, and
we run it again. Forever.

But in about 70% of the years, at least one of the three is better than 2.0. We would never
find out. Nobody would even notice, because no report says *campaign C would have sold more*.

**What you try decides what you learn.** So a decision has two results: what it earns today,
and what it teaches you for next time. People call this *exploring* (trying something to
learn about it) and *exploiting* (using what you know). A good policy does both.

Write down what you believe
---------------------------

To learn, the policy needs a memory. For every campaign it keeps two numbers: the effect that we
expect, and our **doubt**, which says how far off we could be. Together they are our **belief**.

.. list-table:: On the first day
   :header-rows: 1
   :widths: 40 30 30
   :class: input-choices

   * - Campaign
     - Expected effect
     - Doubt
   * - Familiar
     - 2.0
     - 0
   * - A, B and C
     - 1.8
     - 0.5

The belief is part of the **state**, just like the stock. It is something we know now, it affects
what we choose, and our choices change it.

After a promotion we count the orders of that week. Suppose they were 2.3 times normal. Is that
the effect of the campaign? Partly. Demand also goes up and down by itself, so one week can
easily be 0.8 off. We move our belief towards what we saw, but not all the way:

* The **weight** of the new number is 0.5² / (0.5² + 0.8²) = 0.28.
* The new expected effect is 1.8 + 0.28 × (2.3 − 1.8) = **1.94**.
* The doubt falls from 0.5 to **0.42**.

If we were very unsure, the weight is large and we change our mind quickly. If we have seen
a lot already, one odd week hardly matters.

.. literalinclude:: ../../tutorial/bottling_learning.py
   :pyobject: Marketing.learn

``doubt`` and ``mean`` are ordinary ``cb.Array`` fields of the model. ``tried`` and ``seen`` only
keep a record, so that we can look at a year afterwards.

Give doubt a bonus
------------------

Now the choice. For each campaign, add a bonus for doubt to the expected effect, and take the
highest score:

   *score = expected effect + bonus × doubt*

With a bonus of 0.5, a new campaign starts at 1.8 + 0.5 × 0.5 = 2.05. That beats the familiar 2.0,
so it gets a try. If it disappoints, its score drops below 2.0 and we leave it alone. If it does
well, we use it again and become more certain.

The bonus isn't optimism. It is what we are willing to pay for information.

.. literalinclude:: ../../tutorial/bottling_learning.py
   :pyobject: Marketing.choose

Follow one simulated year. After each promotion one belief changes, and with it one score:

.. list-table::
   :header-rows: 1
   :widths: 16 16 16 26 26
   :class: input-choices

   * - Promotion
     - Campaign
     - We saw
     - New expected effect
     - New score
   * - 1
     - A
     - 1.61
     - 1.75
     - 1.96, below 2.0
   * - 2
     - B
     - 0.73
     - 1.50
     - 1.71, below 2.0
   * - 3
     - C
     - 2.27
     - 1.93
     - **2.14**
   * - 4
     - C
     - 1.98
     - 1.94
     - **2.13**
   * - 5
     - C
     - 1.36
     - 1.84
     - **2.01**
   * - 6
     - C
     - 4.21
     - 2.20
     - **2.36**

Look at promotion 5. A weak week almost ended campaign C. In that year C really was the best: its
true effect was 2.23. The policy can't see this number. It only sees noisy weeks.

.. figure:: ../static/campaign_beliefs.svg
   :alt: Three panels. Campaigns A and B are tried once, look poor and are dropped, and the
         doubt about them stays wide. Campaign C is used for the rest of the year and its band
         gets narrow.
   :width: 100%
   :figclass: forecast-plot

   The same year. The line is the expected effect and the band shows the doubt. We stay unsure
   about A and B. That is fine, because we only need to know enough to choose.

Other years go worse. In some, the best campaign has a bad first week and never gets a second
chance. No policy can rule that out. We can only ask how often it goes well, and that is a
question for the simulation.

Put it in the plant
-------------------

Each drink runs its own promotions, but they share one ``Marketing`` model. What we learn from Cola
helps Lemon. When a promotion starts, the drink does four things:

1. Ask marketing for a campaign.
2. Sell for a week, with the real effect of that campaign.
3. Tell marketing how much was ordered.
4. Sell less for a week, because customers have stocked up.

When two drinks have a promotion in the same week, they get the same campaign. The first result
isn't in yet when the second one has to choose.

.. literalinclude:: ../../tutorial/bottling_learning.py
   :pyobject: PromotedDrink.promote

The real effects are drawn anew for every simulated year. They come from the same belief that the
policy starts with. So we don't test the policy on one lucky campaign. We test it on thousands of
years in which other campaigns turn out to be good.

This time we count **profit** instead of cost: €120 for every pallet sold, minus storage and
changeovers. A campaign that sells more must be allowed to win.

Is a stronger campaign better for the plant?
--------------------------------------------

You might want to skip the plant and simply count extra demand. So let's first give all campaigns
the same effect and see what the plant earns:

.. code-block:: text

   Effect of a campaign       1.0      1.5      2.0      2.5      3.0
   Profit per week         65,302   69,528   72,779   75,139   76,881

Going from 1.0 to 1.5 brings €4,226 a week. Going from 2.5 to 3.0 brings only €1,742, less than half.
The line can't make all the extra drinks, and while it tries, the other drinks run out. A
spreadsheet would pay the same for every extra order. The simulation knows about the line.

How much is a try worth?
------------------------

We don't know the right bonus, so we tune it, as we always do. The answer depends on something new:
**how long we can use what we learn.** We run the same policies for a quarter, a year and two years.

.. code-block:: text

   Profit per week against the familiar campaign only
   Bonus           0.0   0.25    0.5   0.75    1.0    1.5    2.0    3.0
   A quarter        +0     +0   -154   -242   -357   -490   -519   -598
   A year           +0     +0   +594   +616   +576   +400   +229    -23
   Two years        +0     +0   +791   +842   +852   +763   +612   +341

.. figure:: ../static/campaign_horizons.svg
   :alt: Over one quarter every bonus above 0.25 loses money. Over one year the best
         bonus is between 0.5 and 1 and earns about 600 euros a week. Over two years it earns
         about 850.
   :width: 100%
   :figclass: forecast-plot

   The same policy, used for a quarter, a year or two years.

* **A quarter is too short.** There are only about nine promotions. We pay for the tries, and then
  the quarter is over. Stay with the familiar campaign.
* **In a year it pays.** A good campaign found in March still earns money in December.
* **In two years it pays more**, and a somewhat larger bonus is fine.
* **Too much curiosity costs money.** With a bonus of 3 we keep trying campaigns that have
  already disappointed.

A manager who is judged every quarter will therefore never try anything new, and by that measure
is right. If your company wants to learn, it has to look at more than a quarter.

Compare it with simpler ideas
-----------------------------

Is the bonus really needed? A simpler idea is to try every new campaign once or three times,
and then stay with the best. We compare them on 2,000 new years, with a bonus of 0.5. The last row
knows the real effects from the start.

.. code-block:: text

                          Profit/week  vs familiar            95% CI
   Familiar only               72,654
   Try each once               72,999         +345      +294 to +397
   Try each three times        72,913         +259      +199 to +320
   Bonus for doubt             73,217         +563      +499 to +628
   Known effects               73,982       +1,328  +1,265 to +1,392

Every kind of trying beats not trying. Trying three times costs more than it teaches, because it
gives a bad campaign two more chances. The bonus does best. It spends its tries on campaigns that
could still turn out to be the best.

Knowing everything from the start would be worth €1,328 a week. The bonus gets €563 of that, or
42%. The rest is the price of finding out.

.. admonition:: Under the hood
   :class: under-the-hood

   In Powell's terms this is a *cost function approximation*: a simple choice of the best option,
   with a tuned extra term. This one is called *interval estimation*, and a close relative
   is the *upper confidence bound*. A *knowledge gradient* policy looks ahead instead. It works
   out how much better the next choice would be after one more try. Problems like this one
   are also known as *multi-armed bandits*.

   The belief is a simplification. It treats the noise as 0.8 in every week, while in our plant it is
   about 0.86, and larger for strong campaigns. High weeks also tend to follow each other. The policy
   doesn't have to be exactly right about this. The simulated plant judges it with the real noise.

When should you do this?
------------------------

Trying things pays when three conditions hold:

* **You will decide again.** Learning is worth nothing for a decision you make once.
* **You could change your mind.** If you would stay with the familiar campaign whatever you saw,
  don't pay for the test.
* **A bad try is affordable.** Here it costs a weak week. If a failure could hurt someone or close
  the plant, test in another way first.

.. admonition:: The idea to keep
   :class: idea-to-keep

   What you try decides what you learn. So sometimes choose an option for what it can teach you.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Belief
     - What you expect, and how sure you are. It is part of the state.
   * - Exploring
     - Trying an option to learn about it.
   * - Exploiting
     - Using the option that looks best now.
   * - Bonus for doubt
     - Extra points for options that you know little about.
   * - Horizon
     - How long you can still use what you learn.

What you learned
----------------

* A policy that always takes the best guess can miss a better option for good.
* Keep the expected effect and the doubt as fields, and update both after each try.
* Draw the hidden truth anew in every replication, so the policy is tested on many possible worlds.
* Tune the bonus for the time that you have. The shorter it is, the less you should explore.
* Extra demand is only worth what the plant can deliver.

Where next
----------

This policy learned about something that we *knew* was uncertain. Some surprises aren't on anyone's
list: a data feed fails, or cleaning suddenly takes twice as long. :doc:`stress_test` goes back to the
policies for the line and tests them on such days.
