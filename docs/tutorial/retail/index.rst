Solve a retail replenishment problem with PyCimba
=================================================

A buyer expects to sell 100 units. Would you order 100? What if
the supplier only ships full cases? And how would you check whether
your new rule worked if you only knew what the shop sold?

Start with a shelf and one day of demand. By the last chapter, your
buyer will decide each Monday whether to order, compete against three other
rules and measure how much it could have saved with perfect foresight.

.. toctree::
   :maxdepth: 1
   :hidden:

   order
   history
   policy
   replay
   decision

.. list-table::
   :header-rows: 1
   :widths: 58 42
   :class: input-choices

   * - Chapter
     - Script
   * - :doc:`order`
     - :download:`retail_order.py <../../../tutorial/retail_order.py>`
   * - :doc:`history`
     - :download:`retail_history.py <../../../tutorial/retail_history.py>`
   * - :doc:`policy`
     - :download:`retail_policy.py <../../../tutorial/retail_policy.py>`
   * - :doc:`replay`
     - :download:`retail_replay.py <../../../tutorial/retail_replay.py>`
   * - :doc:`decision`
     - :download:`retail_decision.py <../../../tutorial/retail_decision.py>`

Run the first script from the repository root.

.. code-block:: console

   $ uv run --extra stats python -m tutorial.retail_order

Open :doc:`order` alongside the script. Each chapter shows the relevant
parts of its program and the output to check. Change one input in the
script, run it again and compare. Each program can run on its own from
the checkout. Later programs import the models from earlier chapters.

Chapters 2 to 5 use the same :download:`sales ledger <../../../tutorial/data/retail.csv>`
and the stock accounting from :doc:`../../guides/inventory_benchmark`.
The import of the benchmark requires the ``highs`` extra. PyCimba runs the
experiments and searches the policy space. SciPy supplies the demand fit
and probability calculations.

Where the example comes from
----------------------------

Part 1 uses the one-order illustration from the Bit Bros
`online retail case <https://bitbros.consulting/case-studies/online-retail-ordering/>`_
and Adam DeJans Jr.'s
`Field Note 08 <https://bitbros.consulting/field-notes/the-order-is-the-decision.pdf>`_.
Parts 2 through 5 build a synthetic shop around the note's negative
binomial example. We invented the purchase terms, ledger, calendar and
buying rules. All reported costs and savings are for these exercises.
