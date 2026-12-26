Renault logistics | Returning empty containers
==============================================

A parts supplier ships components to an assembly plant in reusable containers.
After the parts are unloaded, the empties have to get back to suppliers in time
for the next shipment. A supplier that runs out can use substitute packaging.
A supplier that receives too many empties needs space to store them.

On **Thursday, July 15, 2021**, a depot near Le Havre has 90 empty
containers available in the revised plan. The previous schedule calls
for 83 at 26 suppliers on Friday morning. The dispatcher expects another
158 containers on Friday. The revision moves the next release to Monday.

**Should the depot send the remaining seven containers today?** The
truck routes already reach most of the region. Loading a few more units
could save a Sunday departure. But stock sent to one supplier cannot
cover an unexpected shortage at another, and space at the receiving
sites changes from day to day.

.. figure:: region.png
   :alt: The depot near Le Havre and 35 supplier sites across northwestern France.

   The 35 sites lie 8 to 196 road kilometres from depot 90017100.
   Nearby markers overlap. Site coordinates come from the published
   instances. Coastline from `Natural Earth <https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/>`_.

This case uses three published planning records from the
`Renault inventory routing study <https://arxiv.org/abs/2209.00412>`_.
We vary the information given to the dispatcher and replay the resulting
decisions in PyCimba. The records describe plans. All dispatches, shortages
and costs below are simulation results.

.. toctree::
   :maxdepth: 1
   :hidden:

   network
   simulation
   forecast
   solver
   lookahead
   search
   stress

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Investigation
     - Work in PyCimba
   * - :doc:`network`
     - Reconstruct the routes and identify what the dispatcher knows.
   * - :doc:`simulation`
     - Build the daily process and audit the stock balance. Vary days of cover and reserve independently.
   * - :doc:`forecast`
     - Fit a model to a plan revision and measure its effect on dispatch cost.
   * - :doc:`solver`
     - Use HiGHS to consolidate a fixed manifest into daily routes.
   * - :doc:`lookahead`
     - Simulate the consequences of candidate loads before committing to one.
   * - :doc:`search`
     - Tune a rule on two plans and test its sensitivity to the third.
   * - :doc:`stress`
     - Pair random delays across policies, quantify uncertainty and design a field test.

Work through the :download:`notebook <../../../tutorial/renault.ipynb>`
in a :doc:`source checkout <../../installation>`. The reduced data are included.
From the repository root, run

.. code-block:: bash

   uv run --extra all --with jupyterlab jupyter lab tutorial/renault.ipynb

Start with :doc:`network`. Before running the model, decide whether you
would send the last seven containers. Write down what you would need to know
to change your answer.
