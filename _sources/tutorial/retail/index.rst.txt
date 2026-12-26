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
   :widths: 50 50
   :class: input-choices

   * - Chapter
     - What you'll try
   * - :doc:`history`
     - Check deliveries and fit demand on the first 104 weeks.
   * - :doc:`replay`
     - Compare two buyers on the last 52 weeks.
   * - :doc:`decision`
     - Test your estimate on 100 more ledgers and vary the demand model.

Run the capstone
----------------

Open :download:`retail.ipynb <../../../tutorial/retail.ipynb>` for all
three chapters. Each section uses the same shop. Run the cells in order
and pause before section 3 to predict which buyer saved money.

From the root of your PyCimba checkout, launch the copy in ``tutorial/``.

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats --extra plot --with jupyterlab jupyter lab tutorial/retail.ipynb

The notebook imports :download:`retail.py <../../../tutorial/retail.py>`,
the source for the code on these pages. Keep it alongside that module
in the checkout so it can also use the :download:`ledger <../../../tutorial/data/retail.csv>`
and the stock accounting from :doc:`../../guides/inventory_benchmark`.

To run the same experiments in a terminal, use the command below.
Append ``history``, ``replay`` or ``decision`` to run one chapter.

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail

Where to start
--------------

Start after :doc:`../forecast_policy` to work on missing orders, or
after :doc:`../proving` for a worked backtest.

The problem is inspired by the Bit Bros
`online retail case <https://bitbros.consulting/case-studies/online-retail-ordering/>`_
and Adam DeJans Jr.'s
`Field Note 08 <https://bitbros.consulting/field-notes/the-order-is-the-decision.pdf>`_.
We made up the ledger, supplier calendar and prices so that we can
check the answer against the requests the ledger hides. All reported
savings belong to this synthetic shop.
