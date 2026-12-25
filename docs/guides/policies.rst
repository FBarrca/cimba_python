Compare policies with polymorphic functions
===========================================

**Goal:** keep a process unchanged while swapping the *decision logic* inside
it, and compare the alternatives fairly in one experiment.

Many studies are about policies: how much to reorder, which job to serve
next, where to route a part, when to call in extra staff. The process around
the decision stays the same; only the decision changes. PyCimba
expresses this with two features working together:

* **polymorphic functions:** the decision is a ``@cb.function`` on a policy
  model, and each policy class overrides it;
* **model sweeps:** the policy is a child model, and sweeping that child runs
  every policy as its own design point, in one experiment.

The complete example is ``tutorial/policy_comparison.py``.

The policy interface
--------------------

The base class declares the decision and its signature. Every parameter and
the return value are annotated:

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: Policy

Each policy is a subclass that overrides the function with the **same
signature**, and can have its own parameters:

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: MinMax

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: FixedQuantity

A policy can also have its own processes. This one reviews on a weekly
clock and orders only when a review is due:

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: PeriodicReview

The process that doesn't change
-------------------------------

The store holds its policy as a **child model**, ``policy: Policy``, so any
subclass fits, and it asks the policy what to order. It never mentions a
concrete policy:

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: Store.trade
   :dedent: 4
   :emphasize-lines: 12

Calls through a child, a reference or a list use the implementation of the
model's **actual** class, even though the store's code only knows
``Policy``. This is dynamic dispatch, as in ordinary Python. It's implemented
with a per-class function table, so the store is compiled once and never
recompiled when the policy changes.

One experiment, every policy
----------------------------

Sweep the child. Pass the policy objects to ``cb.sweep``, as separate
arguments or as one list:

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: policy_study

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: compare_policies

A swept child model gives **one model tree per option**. The trials of a
design point contain the store and *only* that point's policy. The other
policies don't exist there at all, so their processes (like
``PeriodicReview``'s clock) and hooks never run anywhere but in their own
design point.

.. cimba-diagram:: tutorial.policy_comparison:policy_study
   :kind: structure
   :direction: LR

In diagrams, the options appear as ``policy (option i)`` edges to
``store.policy#i``. Inside a trial, each option is simply ``store.policy``.

The core report shows means and paired standard errors. Add ``--intervals``
with ``pycimba[stats]`` installed to see 95% Student's t intervals.

.. code-block:: python

   store, results = compare_policies()
   fill = results[store].fill_rate
   change = fill.compare(a=0, b=1)
   print(fill.mean(), change.difference, change.standard_error)
   print(change.confidence_interval(.95))

.. code-block:: console

   $ uv run python tutorial/policy_comparison.py --intervals
   policy          fill rate  mean stock  orders/wk
   OrderUpTo           0.983        42.7       6.98
   MinMax              0.897        42.1       0.85
   FixedQuantity       0.913        40.9       0.96
   PeriodicReview      0.932        52.4       1.00
   fill rate, MinMax - OrderUpTo: -0.0864 (95% CI -0.0915 to -0.0814)
   fill rate, FixedQuantity - OrderUpTo: -0.0699 (95% CI -0.0742 to -0.0656)
   fill rate, PeriodicReview - OrderUpTo: -0.0513 (95% CI -0.0550 to -0.0476)

``results.levels(store.policy)`` returns the policy objects, one per design
point. Ordering every day keeps the fill rate at 98.3%, but it costs seven
orders a week. The two reorder-point policies order less than once a week at
about the same stock, but lose 7–9 points of fill rate. The weekly review
orders exactly once a week and sits in between, at the price of more stock.
Within a replication the policies share a daily demand stream and a
separate lead-time stream. The first order under each policy gets the
first lead-time draw, even if the orders fall on different days. Pair
results by replication when you compare policies.

Which policy would you take to a pilot?
---------------------------------------

Suppose the store wants the lowest mean stock that fills at least 92% of
demand and averages at most 1.1 orders per week. Use the reported means
for a first screen. From the repository root, run this in Python:

.. code-block:: python

   from tutorial.policy_comparison import compare_policies

   store, results = compare_policies()
   outcome = results[store]
   fill = outcome.fill_rate.mean()
   orders = outcome.orders_per_week.mean()
   stock = outcome.mean_stock.mean()
   candidates = [
       (stock[i], type(policy).__name__)
       for i, policy in enumerate(results.levels(store.policy))
       if fill[i] >= 0.92 and orders[i] <= 1.1
   ]
   print(min(candidates) if candidates else "No feasible policy")

Only **PeriodicReview** passes. Daily replenishment fills the most demand
but exceeds the ordering budget. Now lower the target to 91%.
**FixedQuantity** qualifies and saves about 11.5 units of mean stock
(52.4 minus 40.9). Its estimated fill rate clears the new target by just
0.3 percentage points. Before a pilot, freeze the settings and use fresh
replications to check the uncertainty in each limit. The paired intervals
above measure differences from daily ordering. They cannot establish that
a policy clears an absolute service target.

When to change the decision method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All four Python classes here belong to one of
:doc:`Powell's four policy classes <../tutorial/sequential_decisions>`.
Each maps current information directly to an order. Even after tuning
the thresholds, the result is a **policy function approximation** (PFA).
Choose the next experiment based on where the rule struggles:

* **Several actions must fit together.** Try a **cost function
  approximation** (CFA). The :doc:`battery operator <../tutorial/wind_battery>`
  solves for purchases, charging and discharging together, tuning a margin
  to protect against uncertain wind.
* **One action ties up capacity for days.** Try **direct lookahead** (DLA).
  The :doc:`bottling planner <../tutorial/lookahead>` simulates each possible
  run to see which other drinks would run out.
* **The planner misses the decision deadline.** Try a **value function
  approximation** (VFA). The :doc:`learned policy <../tutorial/learned_value>`
  estimates the relative cost of each run from examples computed offline.

Reading results per policy
~~~~~~~~~~~~~~~~~~~~~~~~~~

Results for the store cover every design point. Results for a policy object
cover only the design points where it was selected. Elsewhere its outputs
are ``nan``, because it wasn't there. Here all outputs belong to the
store, so read the weekly policy's fill rate from its row:

.. code-block:: python

   weekly = results.levels(store.policy)[3]
   print(type(weekly).__name__, results[store].fill_rate.mean()[3])

Tuning within a policy
----------------------

Policy parameters are ordinary ``Param`` fields, so they sweep too, and
sweeps inside an option cross with the model sweep:

.. code-block:: python

   daily, weekly = OrderUpTo(), PeriodicReview()
   weekly.level = cb.sweep(110.0, 130.0, 150.0)
   store = Store()
   store.policy = cb.sweep(daily, weekly)       # 2 x 3 = 6 design points

Sweeps cross, so ``OrderUpTo`` also runs once per ``level`` value even
though that parameter doesn't affect it. Those three design points repeat
the same trials. When that matters, use separate options instead:

.. code-block:: python

   lean, generous = MinMax(), MinMax()
   generous.minimum = 60.0
   store = Store()
   store.policy = cb.sweep(OrderUpTo(), lean, generous)

.. _policies-shift-calendar:

Staffing calendars
------------------

When to have how many staff is a policy too. A shift calendar is an ordinary
process that holds and calls ``set_capacity`` in a cycle:

.. code-block:: python

   class Office(cb.Model):
       clerks: cb.Resource = cb.Resource(capacity=0)
       day: cb.Param[int] = 5
       evening: cb.Param[int] = 2
       utilization: cb.Output[float]

       @cb.process(priority=10)                 # before same-time arrivals
       def shifts(self):
           while True:                          # 08-16, 16-20, closed overnight
               self.clerks.set_capacity(self.day)
               cb.hold(8.0)
               self.clerks.set_capacity(self.evening)
               cb.hold(4.0)
               self.clerks.set_capacity(0)      # finish the customer at hand
               cb.hold(12.0)

       @cb.on_end
       def collect(self):
           self.utilization = self.clerks.utilization()

The default ``mode="finish"`` lets clerks finish the customer at hand when a
shift ends. ``mode="preempt"`` sends them home at once: the customers being
served see ``-1`` from their ``hold``, keep their remaining work in their
own fields, and ``acquire`` again. ``utilization()`` divides by the capacity
that was actually staffed, so closed hours don't count as idle time.

``day`` and ``evening`` are parameters, so they sweep like any other. To
compare calendars of different shapes, put the ``shifts`` process on a
calendar child model with a ``cb.Ref`` back to the office, and sweep the
child as above.

.. _policies-any-role:

Any of several roles
~~~~~~~~~~~~~~~~~~~~

A task that either a clerk or a senior can do waits for *one unit of
either* with ``cb.acquire_any``. The request waits in both queues, takes the
first unit either grants, and competes first come, first served with work
that needs one role in particular:

.. code-block:: python

   @cb.process
   def customer(self):
       roles = (self.clerks, self.seniors)
       role = cb.acquire_any(roles)       # the clerk if both are free
       cb.hold(self.service.next())
       roles[role].release()

When the roles that can do a task come from data, build one pool per set
of roles on the host and acquire from the pool. A
``list[cb.Ref[cb.Resource]]`` references resources held elsewhere in the
tree, and its length is configuration, so pools of any size share one
compiled process:

.. code-block:: python

   class Role(cb.Model):
       res: cb.Resource = cb.Resource(capacity=1)

   class Pool(cb.Model):
       resources: list[cb.Ref[cb.Resource]]

   class Task(cb.Model):
       pool: cb.Ref[Pool]
       service: cb.Param[float] = 4.0

       @cb.process
       def work(self):
           role = cb.acquire_any(self.pool.resources)
           cb.hold(self.service)
           self.pool.resources[role].release()

   class Staffing(cb.Model):
       roles: list[Role]
       pools: list[Pool]
       tasks: list[Task]

       def __init__(self, staff: dict[str, int], needs: list[tuple[str, ...]]):
           names = list(staff)
           self.roles = [Role() for _ in names]
           for role, name in zip(self.roles, names):
               role.res.initial_capacity = staff[name]
           pools = {}
           for need in needs:
               if need not in pools:
                   pools[need] = Pool()
                   pools[need].resources = [self.roles[names.index(n)].res for n in need]
           self.pools = list(pools.values())
           self.tasks = [Task() for _ in needs]
           for task, need in zip(self.tasks, needs):
               task.pool = pools[need]

The members are checked when the experiment is built: each must be a
resource of this tree. See :ref:`entity-references`.

Each role keeps its own calendar: a ``set_capacity`` that opens a shift
grants waiting ``acquire_any`` requests like any other. List the role you
would rather use first; it only decides between roles that are free at the
same moment. For a rule that isn't "one unit of any", such as "two clerks or
one senior", wait on a ``cb.Condition(observe=(self.clerks, self.seniors))``
with a predicate for the rule, then acquire what it found (see
:ref:`concepts-condition-observe`).

Rules for ``@cb.function``
--------------------------

* **Explicit.** Only methods decorated with ``@cb.function`` can be called
  from compiled code. Calling an undecorated method gives a compile error
  that says so.
* **Annotated.** Parameters are ``float``, ``int``, ``bool`` or a model
  class. The return type is one of those or ``None``. Defaults are allowed
  for scalar parameters. Arguments are passed by position.
* **Same signature when overriding**, and the override must also carry
  ``@cb.function``. Both are checked when the class is first used.
* **Can do anything a process can:** read and write fields, use entities
  and inputs, call other functions (recursion works), spawn models, and even
  block with ``cb.hold`` or ``get``. Don't block inside a function called
  from a predicate or event.
* **Plain Python on the host.** ``OrderUpTo().order_quantity(0.0, 40.0)``
  runs as a normal method, which is handy for unit-testing policy logic.
* Names reserved by ``cimba.Model`` (such as ``describe``) can't be used.

Rules for sweeping a model
--------------------------

* Sweep a **child** field (``policy: Policy``) with model objects of that
  type. Each option gets its own model tree, and each trial contains only its
  design point's option.
* Options must not be used anywhere else in the tree; a reference into an
  option from outside would dangle in the other trees, and
  ``cb.Experiment(...)`` rejects it, naming the design point. Link such a
  reference to the child instead, ``policies, targets =
  cb.sweeps([a, b], [a.node, b.node])``, so it follows the selected option.
  An option may reference the rest of the model, for example a policy with
  a ``store: cb.Ref["Store"]`` back-reference.
* Classes are compiled once, however many options and design points there
  are. ``results.meta.variants`` reports how many model trees were run.
* The model sweep crosses with every other sweep, including sweeps of
  parameters inside the options.
