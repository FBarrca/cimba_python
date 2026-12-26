Albert Heijn | From store appointments to dispatch
===================================================

**Who can still change what?** On Friday afternoon two stores need
a delivery. The planner promised the next visit for Saturday afternoon.
The truck holds 26 roll containers. The two orders total 30.

The dispatcher can send another truck. The planner could have scheduled
an earlier Saturday visit, reducing the volume due on Friday. The fleet
manager could have arranged extra capacity before either order arrived.
Each decision belongs to someone with different information and a
different deadline.

Start with :doc:`decisions`. Following Warren Powell's approach to
sequential decision analytics, identify the actions first. Then model
the information available to each decision maker, build a simulator
and compare policies against a common objective.

.. toctree::
   :hidden:
   :maxdepth: 1

   decisions
   simulation
   evidence
   reconstruction
   forecast
   shipments
   lookahead
   mixed
   fleet
   dispatch
   evaluation
   contracts
   calibration
   scale
   joint

Part I. Find and frame the decisions
-------------------------------------

#. :doc:`decisions` traces one exception back to the decisions that created it.
#. :doc:`simulation` turns the state transition into a PyCimba process.
#. :doc:`evidence` separates the published problems from the teaching network.
#. :doc:`reconstruction` builds two possible 207-store demand panels from Table 1.

Part II. Design the repeating week
-----------------------------------

#. :doc:`forecast` estimates the load until the next appointment.
#. :doc:`shipments` chooses direct trips, a shared route or a mix.
#. :doc:`lookahead` chooses store groups, delivery times and buffer space.
#. :doc:`mixed` combines direct and shared trucks in the weekly optimization.
#. :doc:`fleet` assigns trucks and moves departures within a loading window.

Part III. Operate the plan and price flexibility
-------------------------------------------------

#. :doc:`dispatch` compares rules for hiring a truck or using standby.
#. :doc:`evaluation` tests the policies on the same simulated orders.
#. :doc:`contracts` chooses a timetable, reservation quantity and dispatch
   rule together, then tests the combination on fresh weeks.

Part IV. Test all 207 stores
-----------------------------

#. :doc:`calibration` fits two network parameters, checks withheld plans
   and compares policies on the frozen network.
#. :doc:`scale` tests sensitivity to three alternative, uncalibrated
   geographies and compares dispatch rules.
#. :doc:`joint` links route design, fleet, 15-minute depot timing and
   standby decisions under a mean-CVaR criterion, then compares the
   resulting plans with published solution E.

Evidence and code
-----------------

The case follows Vishal Gaur and Marshall L. Fisher's
`A Periodic Inventory Routing Problem at a Supermarket Chain <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_
(*Operations Research*, 2004, 52(6), 813–822). The authors describe
Albert Heijn's repeating delivery schedule, the VVM heartbeat. We
recalculate comparisons from their three 207-store problems. The worked
examples start with five stores and expand to 207 synthetic stores.
We could not obtain the original store-level files.

From a :doc:`source checkout <../../installation>` with PyCimba installed,
run the following at the repository root.

.. code-block:: bash

   python -m tutorial.albert_heijn
   python -m tutorial.albert_heijn_mixed
   python -m tutorial.albert_heijn_fleet
   python -m tutorial.albert_heijn_levels
   python -m pytest -q tests/tutorial/test_albert_heijn*.py

The :download:`planner and simulation <../../../tutorial/albert_heijn.py>`
and :download:`input model <../../../tutorial/albert_heijn_data.py>`
run offline.
