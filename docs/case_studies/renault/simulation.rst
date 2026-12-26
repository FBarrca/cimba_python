2. Separate planned cover from a buffer
=======================================

The cover policy has two parameters. Set the number of calendar days
to cover and the reserve per stop before the replay. Keep both fixed
as the policy responds to daily changes in inventory and supply.

On July 15, the depot has 90 containers in the July 14 replay. The
July 12 schedule still predicts a Friday release of 158. Only the
simulator knows it will be zero.

A **cover rule** fills a stop to meet dated requirements. A **buffer**
adds units beyond that target to protect against revisions. Both can put
the same number of containers on a truck, for different reasons.

.. csv-table:: First departure day under the July 14 replay
   :header: Days of cover, Reserve per stop, Stops, Units sent, Left at depot

   1, 0, 26, 83, 7
   3, 0, 26, 83, 7
   1, 2, 26, 90, 0
   5, 0, 26, 90, 0

Three calendar days include Saturday and Sunday, both with zero planned use.
Five include Monday and Tuesday. The five-day rule puts the spare seven
toward future requirements at stops already on the manifest. The reserve
rule adds up to two units per stop even where no further requirement
is forecast. Both rules give nearer suppliers priority within a date.
That tie break matters when available stock runs out.

Build the daily process
-----------------------

In PyCimba, a ``cb.Model`` holds state across events. ``cb.Param`` holds
a setting fixed during a trial. ``cb.Array`` holds the mutable stock and
load by site. ``cb.Output`` collects the totals we compare across trials.

.. literalinclude:: ../../../tutorial/renault.py
   :pyobject: Packaging.run_days

``cb.hold(1.0)`` advances one calendar day. Keep the order of events intact.
If deliveries arrived before consumption, a truck leaving on Thursday
could erase Thursday morning's shortage. With zero opening stock, the
first **41 substitutes in this replay** are unavoidable. A replay below that figure
would reveal a timing error.

The dispatcher opens a stop only if tomorrow's forecast exceeds the
supplier's remaining stock. It fills confirmed stops up to the requested
cover, subject to today's allowance and available supply. A reserve uses
only leftover capacity on those stops.

.. literalinclude:: ../../../tutorial/renault.py
   :pyobject: manifest

Find the first day the policies diverge
---------------------------------------

.. code-block:: python

   import numpy as np
   from tutorial.renault import DATES, ledger

   one, stock_one = ledger(2, 1)
   three, stock_three = ledger(2, 3)
   day = np.flatnonzero((one != three).any(axis=1))[0]
   np.testing.assert_array_equal(stock_one[:day], stock_three[:day])
   print(DATES[day], one[day].sum(), three[day].sum())  # 19/07/2021 60.0 91.0

Both policies start Monday with the same stock. The depot releases 91
containers. One-day cover sends 60 and retains 31. Three-day cover sends
all 91. Both pay 3,590 for eight routes. From Tuesday onward, feed each
policy its own closing balances. Resetting both to the same inventory
each morning would erase the effect of Monday's extra shipment.

Audit one supplier
------------------

Use ``cb.Dataset.capture()`` on the loads and closing stocks. The helper
``ledger`` reshapes each sequence of 35 observations per date into a
matrix. The depot appears in the allowance table but not in the ledger.

.. code-block:: python

   from tutorial.renault import DATA, ledger, LIMIT

   site = DATA["suppliers"].index("28610400")
   for days in (3, 5):
       loads, closing = ledger(scenario=2, horizon=days)
       print(loads[7, site], closing[9, site], LIMIT[site + 1, 9])

.. figure:: closing.png
   :alt: Supplier 28610400 holds extra stock from July 24 to August 2 under five-day cover.

   The shaded period starts when the overnight allowance drops to two.

On July 22, supplier 28610400 receives seven containers under three-day
cover and nine under five-day cover. It consumes five on Friday and none
over the weekend. On Saturday the allowance falls to two. The longer
rule leaves four on site. Over the remaining ten nights, the two extra
containers cause 19 excess container-nights, costing **41,230**.

Compare whole dispatch histories
--------------------------------

.. literalinclude:: ../../../tutorial/renault.py
   :pyobject: study

``cb.sweeps`` binds the scenario, cover and reserve in each row together.
The command prints all 27 rows. These are the nine without a reserve.

.. code-block:: bash

   uv run python -m tutorial.renault

.. csv-table:: Total cost over 19 days
   :header: Replay, One day, Three days, Five days

   July 12, 45326, 32611, 26798
   July 13, 93611, 79172, 95294
   July 14, 78006, 75076, 112794

Under the July 14 revision, five days saves 698 in freight and avoids 14
substitutes worth 2,814 compared with three days. The charge at supplier
28610400 accounts for the entire increase in excess costs. The net
penalty is 41,230 − 698 − 2,814 = **37,718**.

Now hold cover at one day in the same replay. A two-unit buffer
reduces substitutes from 158 to 135 and cuts trips from 68 to 47.
It also raises excess charges from 15,190 to 101,990. The total rises
from 78,006 to 150,952. The reserve improves service at a high cost.

Next, :doc:`forecast` changes the information behind the load.
