Starting with containers in circulation
=======================================

If the dispatcher takes over on 27 May, what did the previous shift leave?
This sensitivity scenario opens with **173 units at suppliers and 117 at the
depot**. The first release then adds the region's 116 at the depot. Only the
173 already at suppliers can serve the first morning, and they must be at
the right sites.

The published snapshot reports zero initial units everywhere in this region.
All 48 earlier vintages also show zero for this type at the selected sites
where present. These files cannot establish actual opening balances. The reference
implementation (InventoryRoutingLNS.jl) reads the same
``initial_inventory`` column and uses it directly; it neither estimates
opening stock nor carries balances between snapshots. Our default does
the same.
We therefore keep the empty start as a benchmark and reconstruct one
possible handover from a separate week of plans.

Reconstruct the previous evening
--------------------------------

Use snapshot 210520 for the same sites. Fix the network before replaying
the week. The region was selected from the later plan, so this is a
conditional scenario for these 35 suppliers, not a historical backtest.

#. Start on 20 May with the published zeros. From 20 through 26 May use
   the older file's planned requests as a deterministic scenario. Post the
   region's share of each release and consume prior stock each morning.
   Substitute any shortages.
#. Dispatch under one fixed incumbent rule. Give tomorrow's uncovered
   requirements a €400 priority premium, use five days of cover and no
   buffer, and respect the older nightly limits. The five-day window
   matches the original builder. Only the **May 20 forecast** supplies
   estimates beyond May 26. The incumbent never sees the May 26 plan
   revisions or any test shocks.
#. Use the same truck and receipt logic as the scored simulation. All
   trucks arrive by their departure evening. Carry every site balance
   into May 27, with nothing in transit. Reset performance counters.
   The 21-day bill excludes the preceding week's costs.

The region's share of the seven releases sums to 560 units (646 before
the share). Of 359 planned requests, the first 89 require substitutes and
the remaining 270 consume reusable stock. That leaves **560 − 270 = 290**
units in circulation. This accounting
preserves the published May 27 release stream and counts each date once.

.. code-block:: python

   from tutorial.renault.model import Network, opening_stock

   stock = opening_stock()
   assert (stock[:-1].sum(), stock[-1]) == (173, 117)
   network = Network()          # default: published initial_inventory (zero)
   network.opening_cover = 5    # this chapter's reconstructed opening

Re-optimize at 95% mean fill
-----------------------------

Keep this opening fixed across all 81 designs and use the same
:doc:`service` constraint with a higher illustrative floor of 95%.
On 64 common tuning paths (seed 57121), the lowest-cost qualifying rule
uses 10 days of cover, a three-day buffer and €150 priority. It also has
the lowest unconstrained tuning cost. Cover hits the top of the menu, so
the result is limited to the tested settings. 34 of 81 designs qualify.

Use 512 fresh matched paths (seed 57122) for validation. Freeze the selected
rule and vary only the incumbent's cover. A one-day incumbent leaves most
units at the depot. A ten-day incumbent sends more out before handover.

.. list-table::
   :header-rows: 1

   * - Prior rule
     - Suppliers
     - Depot
     - Mean first-day misses
     - Mean fill
     - Mean cost
   * - Empty benchmark
     - 0
     - 0
     - 80.5
     - 82.77%
     - €40,376
   * - One day
     - 73
     - 217
     - 17.1
     - 95.54%
     - €47,451
   * - Five days
     - 173
     - 117
     - 8.3
     - 96.14%
     - €45,864
   * - Ten days
     - 238
     - 52
     - 9.7
     - 96.09%
     - €45,859

The five-day opening gives a 95% interval of **96.04–96.25%** for mean
fill. Individually, 428 of 512 paths (83.6%) meet 95%. The largest change
comes from inheriting stock. On the same five-day opening the previous 80%
policy already fills 96.38%, but costs €50,839 on average, mostly because
it leaves €25,585 of excess at the depot.

The region inherits 290 units on top of its 1,274 units of releases over
the 21 days. The selected rule incurs €26,492 of supplier excess and €170
of depot excess on average. Before using these figures for a decision,
confirm which units actually belong to this region and obtain a physical
stock count. Moving the empty start back one week does not establish a
steady state. The sensitivity check varies placement while keeping the
inherited total fixed.

Run ``uv run --extra optimize --extra stats python -m tutorial.renault.continuing``
or section 8 of the :download:`notebook <../../../tutorial/renault.ipynb>`.
The :download:`experiment <../../../tutorial/renault/continuing.py>` sets
``opening_cover = 5`` explicitly. Every other script and chapter uses the
published ``initial_inventory``.
