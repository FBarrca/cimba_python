Solve a retail replenishment problem with PyCimba
===================================================

Should you stock 100 units if you expect to sell 100? Build a PyCimba
model, run six stock levels against the same requests, then turn the
experiment into a buyer that makes a new decision every Monday.

Run your first experiment
-------------------------

From the root of this repository, start Python with
``uv run --extra stats --extra optimize --extra highs python``.
Paste this block to compare two shelf quantities on 20,000 simulated days.

.. code-block:: python

   import cimba as cb
   from tutorial.retail_order import Shelf

   shelf = Shelf()
   shelf.stock = cb.sweep(100, 131)
   trials = cb.Experiment(shelf, replications=20_000, seed=21).run()[shelf]
   print(trials.cost.mean().round(2))

You should see ``[84.13 69.48]`` in euros. Change the two numbers in
``cb.sweep`` to test another pair. In part 1 you'll see where the
costs come from and how to measure the uncertainty in the saving.

.. toctree::
   :maxdepth: 1

   order
   history
   policy
   replay
   decision

What you'll build
-----------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Experiment
     - PyCimba tools
   * - :doc:`Compare orders <order>` and enforce an invoice minimum
     - ``cb.Model``, ``cb.sweep``, ``cb.Samples``
   * - :doc:`Audit a ledger <history>` and reconcile delayed shipments
     - ``cb.inputs.trace``, ``cb.Dataset``, ``.trial()``
   * - :doc:`Optimize a buying rule <policy>` over 52 weekly reviews
     - ``@cb.process``, ``cb.decision``, ``cb.Optimization``
   * - :doc:`Replay one year <replay>` under different demand assumptions
     - ``cb.inputs.generated``, ``.realization()``
   * - :doc:`Measure regret <decision>` on independent years
     - ``.prefix()``, ``.compare()``, ``.confidence_interval()``

Each Python exercise includes its own imports. The model definitions
come straight from the working scripts. Run them end to end with these
commands, saving the synthetic answer key for part 5.

.. code-block:: console

   $ uv run --extra stats python -m tutorial.retail_order
   $ uv run --extra highs python -m tutorial.retail_history
   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_replay
   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_replay --reveal

The weekly model shares the accounting code in
:doc:`../../guides/inventory_benchmark`. Importing that module brings in
the ``highs`` extra. SciPy supplies the demand fit and probability
calculations. PyCimba runs the experiments and searches the policy space.

Where the example comes from
----------------------------

Part 1 uses the one-order illustration from the Bit Bros
`online retail case <https://bitbros.consulting/case-studies/online-retail-ordering/>`_
and Adam DeJans Jr.'s
`Field Note 08 <https://bitbros.consulting/field-notes/the-order-is-the-decision.pdf>`_.
Parts 2 through 5 build a synthetic shop around the note's negative
binomial example. We invented the purchase terms, ledger, calendar and
buying rules. All reported costs and savings are for these exercises.
