Run the notebooks
=================

Start with the queue or choose a question below. Each notebook contains a
worked run with its figures. When chapters share a notebook, run the earlier
cells first. They build the model and inputs for the next experiment.

Use a :doc:`source checkout <../installation>`. The notebooks import the same
models and read the same data as the chapters. Keep them in ``tutorial/``.
From the root of the checkout, launch JupyterLab with the tutorial extras.

.. code-block:: bash

   uv run --extra all --with jupyterlab jupyter lab tutorial/queue.ipynb

Open another notebook from the JupyterLab file browser. Run the cells in
order, make a prediction, then change one input and rerun the experiment.
To get back to the original results, restore the input and restart the
kernel before running all cells.

The first run includes compilation. The longer examples use smaller training
sets or fewer replications in the notebook. Use the chapter scripts to
reproduce the full results printed in the book.

Cimba concepts
--------------

.. list-table::
   :header-rows: 1
   :widths: 23 77
   :class: input-choices

   * - Chapters
     - Notebook
   * - 1
     - :download:`Why is there a queue when the clerk has time to spare? <../../tutorial/queue.ipynb>`
   * - 2–4
     - :download:`Who gets the next turn? <../../tutorial/resources.ipynb>`
   * - 5–6
     - :download:`Where does work pile up? <../../tutorial/flow.ipynb>`
   * - 7–8
     - :download:`Which features of demand change the decision? <../../tutorial/forecasts.ipynb>`
   * - 9–11
     - :download:`What can the model know when it predicts? <../../tutorial/live_forecasts.ipynb>`
   * - 12–13
     - :download:`When should a probability change an action? <../../tutorial/classification.ipynb>`
   * - 14
     - :download:`How much is a better setting worth? <../../tutorial/optimization.ipynb>`

Sequential decision analytics
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 23 77
   :class: input-choices

   * - Chapters
     - Notebook
   * - 15–18
     - :download:`When should a plant abandon its fixed plan? <../../tutorial/plans.ipynb>`
   * - 19
     - :download:`How much should the plant trust its forecast? <../../tutorial/forecast_policy.ipynb>`
   * - 20
     - :download:`How much wind should we count on? <../../tutorial/battery.ipynb>`
   * - 21–22
     - :download:`Can a policy learn to look ahead? <../../tutorial/lookahead.ipynb>`
   * - 23–25
     - :download:`Would you put this policy in charge? <../../tutorial/pilot.ipynb>`

More inventory decisions
------------------------

.. list-table::
   :header-rows: 1
   :widths: 23 77
   :class: input-choices

   * - Chapters
     - Notebook
   * - Single order
     - :download:`How much should the shop buy today? <../../tutorial/newsvendor.ipynb>`
   * - Inventory guides
     - :download:`What price would you pay for better service? <../../tutorial/inventory.ipynb>`
   * - Retail capstone
     - :download:`From sales records to better orders <../../tutorial/retail.ipynb>`
