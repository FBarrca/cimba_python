Renault logistics | Designing a replenishment policy
====================================================

A parts supplier ships components to an assembly plant in reusable containers.
After the parts are unloaded, the empties have to get back to suppliers in time
for the next shipment. A supplier that runs out can use substitute packaging.
A supplier that receives too many empties needs space to store them.

**Which replenishment policy should a depot use to supply 35 parts
suppliers as their requirements change?** We want to minimize the combined
cost of freight, substitute packaging and excess stock over 19 days.

Start with two policies. Each morning, both identify suppliers whose
remaining stock falls short of tomorrow's planned use. One sends enough
to cover tomorrow. The other tries to cover the next three days at those
same stops. Both respect available supply and today's storage allowances.

In the July 14 replay, the policies produce identical shipments for four
days. On Monday, July 19, the first sends 60 containers and the second
sends 91. Both use eight routes. The extra 31 containers change what the
depot and the suppliers have available on Tuesday. We follow each policy's
own inventory through August 2 to find out whether loading ahead pays.

.. figure:: region.png
   :alt: The depot near Le Havre and 35 supplier sites across northwestern France.

   The 35 sites lie 8 to 196 road kilometres from depot 90017100.
   Nearby markers overlap. Site coordinates come from the published
   instances. Coastline from `Natural Earth <https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-land/>`_.

This case uses three published planning records from the
`Renault inventory routing study <https://arxiv.org/abs/2209.00412>`_.
We run each policy against the same sequence of releases and requirements
in PyCimba. The records describe plans. All dispatches, shortages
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
     - Build a rollout policy that compares future costs every morning.
   * - :doc:`search`
     - Tune a rule on two plans and test its sensitivity to the third.
   * - :doc:`stress`
     - Pair random delays across policies, quantify uncertainty and design a field test.

Work through the :download:`notebook <../../../tutorial/renault.ipynb>`
in a :doc:`source checkout <../../installation>`. The reduced data are included.
From the repository root, run

.. code-block:: bash

   uv run --extra all --with jupyterlab jupyter lab tutorial/renault.ipynb

Start with :doc:`network`. Write down the information your policy needs
each morning, how it allocates scarce containers and the conditions
under which you would replace the one-day baseline.
