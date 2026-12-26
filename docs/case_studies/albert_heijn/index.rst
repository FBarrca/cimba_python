Albert Heijn | Plan the week, dispatch the day
==============================================

On Friday afternoon two stores order 18 and 12 roll containers. The
planned truck holds 26. The dispatcher hires another vehicle at a
premium. The planner could have avoided this with an earlier Saturday
visit, or by leaving room on the truck. Each decision belongs to someone
with different information and a different deadline.

Gaur and Fisher studied this problem at Albert Heijn's distribution
centres in `A Periodic Inventory Routing Problem at a Supermarket Chain
<https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_
(*Operations Research*, 2004). This case uses their problem to show the
sequential decision analytics workflow in PyCimba.

#. :doc:`decisions` names who decides what, and when, before choosing a model.
#. :doc:`simulation` writes state, decision, information and transition as
   one ``cb.Model``.
#. :doc:`policies` builds PFA, CFA and DLA policies and compares them on
   identical simulated weeks.
#. :doc:`scale` runs the same ideas on 207 reconstructed stores and compares
   them with the paper's best published plan.

.. toctree::
   :hidden:
   :maxdepth: 1

   decisions
   simulation
   policies
   scale

**What is real and what is simulated.** The capacity of 26 containers,
the daily demand means and the published plan costs come from the paper.
The five-store network, order scenarios, cost premiums and all policy
results are simulations. We could not obtain the original store-level
files, so no result here is a claim about Albert Heijn's operations.

From a :doc:`source checkout <../../installation>`, run the example and
its tests at the repository root.

.. code-block:: bash

   python -m tutorial.albert_heijn
   python -m pytest -q tests/tutorial/test_albert_heijn*.py
