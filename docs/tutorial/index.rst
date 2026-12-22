.. _tutorial:

Tutorial
========

The tutorial has two sections. The first teaches you to use PyCimba. The second
uses it to make better decisions.

.. list-table::
   :header-rows: 1
   :widths: 32 68
   :class: input-choices

   * - Section
     - Read it to
   * - :doc:`cimba_concepts`
     - Build models, drive them with data, forecasts and fitted models, and run
       and optimize experiments.
   * - :doc:`sequential_decision_analytics`
     - Turn a planning problem into a policy, tune it, compare it with better ones
       and decide which to use.

New to PyCimba? Start with :doc:`chapter 1 <mm1>`. If you only have half an hour,
read that and then :doc:`chapter 7 <averages>`, where a good plan fails.

Every page has a matching script in the repository's ``tutorial/`` directory. Run
them from the repository root:

.. code-block:: bash

   uv run python tutorial/tut_1_1.py

.. toctree::
   :maxdepth: 2
   :hidden:

   cimba_concepts
   sequential_decision_analytics
