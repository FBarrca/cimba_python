A retail buying project
=======================

A buyer reviews stock every Monday. Last year the shelf was empty at the
end of 15 weeks. A colleague wants to order earlier. Finance wants to know
how much that would save. The only history you have is a sales ledger.
**How will you price the sales you never saw?**

In this five-part project you will make a purchase order, estimate demand,
run two buyers through the same year and write a recommendation. Each part
has a calculation you can check by hand and an experiment to try in Python.

.. toctree::
   :maxdepth: 1

   order
   history
   policy
   replay
   decision

Start here
----------

Use a checkout of the repository. Run these commands from its root, where
``pyproject.toml`` lives. The first uses SciPy from the development
environment. The weekly shop imports the inventory benchmark, so the
remaining commands include the ``highs`` extra.

.. code-block:: console

   $ uv run python -m tutorial.retail_order
   $ uv run --extra highs python -m tutorial.retail_history
   $ uv run --extra highs python -m tutorial.retail_replay

Save the last exercise, ``--reveal``, until you have written down your
recommendation. No retailer account, API key or external data is needed.

You can follow the argument with basic Python. If the simulation code is
new to you, :doc:`../mm1` introduces a process and :doc:`../inventory`
introduces recorded inputs. The project is a companion to the 25 chapters.

Where the example comes from
----------------------------

The starting point is the Bit Bros
`online retail case <https://bitbros.consulting/case-studies/online-retail-ordering/>`_
and Adam DeJans Jr.'s
`Field Note 08 <https://bitbros.consulting/field-notes/the-order-is-the-decision.pdf>`_.
Part 1 checks the public one-order illustration. The weekly exercise uses
the note's negative binomial example as a starting point for our own
synthetic shop.

We invented the purchase terms, calendar, ledger and buying rules. The
financial results below belong to these exercises. The retailer's records
and production model are private.

The scripts share the order timing and accounting from
:doc:`../../guides/inventory_benchmark`. The benchmark uses a seasonal
forecast. Here we start with stable weekly demand so that we can see
exactly what the sales ledger hides.
