From sales records to better orders
===================================

In week 113 the shop sold three units. Another buyer says the shop
could have sold thirty. The sales ledger is complete. How could both
buyers be right?

This optional capstone follows one shop, one product and one decision
every Monday. Use PyCimba to replay the old buyer's orders. Then
replace the buyer, keep the same customers and see who spends less.
The hard part is working out how many units customers wanted.

.. toctree::
   :maxdepth: 1
   :hidden:

   history
   replay
   decision

.. list-table::
   :header-rows: 1
   :widths: 58 42
   :class: input-choices

   * - Chapter
     - Run alongside it
   * - :doc:`history`
     - :download:`retail_history.py <../../../tutorial/retail_history.py>`
   * - :doc:`replay`
     - :download:`retail_replay.py <../../../tutorial/retail_replay.py>`
   * - :doc:`decision`
     - :download:`retail_decision.py <../../../tutorial/retail_decision.py>`

Start after :doc:`../forecast_policy` if you want to try the problem
of missing orders, or after :doc:`../proving` for a worked backtest.
The three scripts run independently from the repository root. Start
with the first one and keep the last one for when you've made a prediction.

.. code-block:: console

   $ uv run --extra highs --extra stats python -m tutorial.retail_history

The :download:`ledger <../../../tutorial/data/retail.csv>` has 156 weeks.
We'll use 104 to fit demand and choose a rule, then replay the last
52. The scripts share the stock accounting in
:doc:`../../guides/inventory_benchmark`. Importing that module needs
the ``highs`` extra. The capstone uses the same ``Shop`` process throughout.

The problem is inspired by the Bit Bros
`online retail case <https://bitbros.consulting/case-studies/online-retail-ordering/>`_
and Adam DeJans Jr.'s
`Field Note 08 <https://bitbros.consulting/field-notes/the-order-is-the-decision.pdf>`_.
We made up the ledger, supplier calendar and prices so that we can
check the answer against the requests the ledger hides. All reported
savings belong to this synthetic shop.
