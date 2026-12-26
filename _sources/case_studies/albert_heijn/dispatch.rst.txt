Decide whether to use standby
==============================

A store's actual order exceeds its allocated space. The depot can
always hire another truck at 1.5 times the regular tour cost. Assume
one standby trip is available this week at the regular rate. Once
spent, it cannot cover another overflow. At this stage the booking
fee is sunk. We decide whether to pay it in :doc:`contracts`.

Freeze the timetable. At each departure compare three policies.

* **Greedy** uses standby on the first overflow, choosing the longest
  tour if several spill together.
* **CFA** puts an opportunity cost on spending the allowance. With a
  threshold of 200, using standby must save at least 100 cost units.
  The threshold falls to zero in the final slot.
* **Direct lookahead (DLA)** compares using standby now with keeping
  it for the rest of the week. Roll out later decisions on each of
  the 52 training weeks. Average the tour length that standby would
  cover later, counting zero if unused. Use it now when the longest
  current spill is at least that long.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: continuation

The backward loop computes all twelve comparisons once. At the final
slot there is no future saving. At earlier slots each training scenario
uses the later decisions already computed. The dispatcher sees a
threshold indexed by slot, never the best future trip in the live week.
This approximation ignores information about the day's demand shock
that might be inferred from earlier orders.

Next, :doc:`evaluation` tests whether the added flexibility pays for itself.
