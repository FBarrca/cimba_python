.. _tutorial:

Tutorial
========

.. toctree::
   :maxdepth: 2
   :hidden:

   notebooks
   cimba_concepts
   sequential_decision_analytics
   newsvendor
   retail/index

This is a textbook in 25 short chapters. It starts with a single queue and ends with
a policy that you could defend in front of your colleagues. You need some Python. You don't
need to know simulation, statistics or optimization.

**Try it in Jupyter.** :doc:`Open the notebooks <notebooks>` to change the models,
run experiments and check your predictions. Start with a queue whose waiting
times you can work out by hand.

.. rubric:: Why simulate?
   :class: page-part

Think of a decision you make at work every week: how much to order, what to produce
next, when to send the van. You choose, then demand surprises you, and next week you
choose again with whatever is left.

A spreadsheet handles this badly. It works with averages, and the trouble comes from
the days that aren't average. Trying things out on real customers is slow and
expensive. A **simulation** is the third way. You build a small copy of the system on
your computer, let thousands of different months happen to it, and see how each way of
deciding turns out.

That takes two skills, so the book has two sections.

.. list-table::
   :header-rows: 1
   :widths: 30 18 52
   :class: input-choices

   * - Section
     - Chapters
     - After it you can
   * - :doc:`cimba_concepts`
     - 1 to 14
     - build a copy of a system, feed it with data and forecasts, and find good
       settings for it
   * - :doc:`sequential_decision_analytics`
     - 15 to 25
     - find, test and defend a good way to make decisions that return again and again

Two optional examples sit alongside the 25 chapters.

* :doc:`newsvendor` takes you from one shelf to a two-product order
  with a supplier minimum. You can try it after :doc:`mm1`.
* :doc:`retail/index` is a three-chapter capstone. Rebuild a shop's
  stock from its sales ledger, test a different buyer and check
  the answer against requests hidden by stockouts.

.. rubric:: How a chapter works
   :class: page-part

Every chapter answers **one question** about one small business. The box at the top
gives the question, what you will learn, and the chapters it builds on. At the end you
find the one idea to keep, the words to remember, a summary and what comes next.

Boxes called *Under the hood* have technical details. Skip them the first time.

The chapter box links to a worked notebook. Several chapters share the same
experiment. Start at the top of the notebook so the later cells have the data
they need.

To run the chapter scripts in a terminal, start at the repository root.

.. code-block:: bash

   uv run python tutorial/tut_1_1.py

The results on the pages come from these scripts. The businesses are made up, but the
effects are real ones that you will meet in your own work.

.. rubric:: Where to start
   :class: page-part

* **You are new to PyCimba.** Read chapters 1 to 6 in order. They build on each other.
* **You know another simulation library.** Read :doc:`mm1`, look through chapters 2 to
  6, and start properly with :doc:`forecasting`.
* **You want to make better decisions.** Read :doc:`mm1`, :doc:`forecasting` and
  :doc:`optimization`. Then go to :doc:`sequential_decisions`.
* **You have one hour.** Read :doc:`sequential_decisions` and :doc:`averages`. They show
  what this is all for, and you can skip the code.

If you forget what a word means, look in the :doc:`glossary <../concepts/glossary>`.
