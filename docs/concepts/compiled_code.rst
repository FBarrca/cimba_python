Writing compiled code
=====================

Methods decorated with ``@cb.process``, ``@cb.on_start``, ``@cb.on_end``,
``@cb.predicate`` and ``@cb.event`` are compiled to machine code with
`Numba <https://numba.readthedocs.io/>`_ in *nopython* mode. That's what makes
trials fast and lets them run in parallel without the GIL. It also means
their bodies use a subset of Python. This page lists what works, what
doesn't, and the idioms that make the difference painless.

What ``self`` is
----------------

Inside a compiled method, ``self`` is a **typed view** of one trial's record
for that model instance, not the Python object. Through it you can:

* read and write plain, ``Param`` and ``Output`` fields
  (``self.on_hand -= shipped``, ``self.served += 1``);
* call entity methods (``self.queue.get(1)``);
* read inputs (``self.demand.now()``);
* follow children, references and lists
  (``self.network.facilities[i].on_hand``), and point a reference at
  another model (``link.next = head``);
* loop over a list (``for facility in self.network.facilities``);
* index, assign and loop over array fields (``case.joins[slot] += 1``);
* pass predicates and events (``wait_until(self.is_ready)``,
  ``cb.schedule(self.fire, 2.0)``).

Host-only attributes (unannotated ones like ``self.name``) and undecorated
methods of the class are **not** visible; ``@cb.function`` methods are.

What you can use
----------------

* Numbers and booleans, arithmetic, ``math`` functions, ``min``/``max``/
  ``abs``, ``int()``/``float()``/``bool()``.
* ``if``/``elif``/``else``, ``while``, ``for i in range(...)``, ``break``,
  ``continue``, local variables and tuples.
* Most of NumPy's scalar and array math (``np.sin``, ``np.sqrt``,
  ``np.int64``, small local arrays).
* **Module-level constants**: numbers, tuples and NumPy arrays defined at
  the top of your module (``TRANSITION_PROBS[at, j]``). They are frozen into
  the compiled code when the class is first compiled.
* **IntEnum members**: members of an ``enum.IntEnum`` (``NodeKind.TASK``),
  also frozen at compile time. They compare with members and with integers
  (``==``, ``!=``, ``<``), work in ``if``/``elif`` chains and ``match``
  statements, take part in
  arithmetic, convert with ``int()``, ``float()`` and ``bool()``, index NumPy
  arrays and model lists, and can be passed wherever an ``int`` or ``float``
  is expected (``self.log.record(kind)``). Fields and ``@cb.function``
  parameters can be typed with the enum: see :doc:`models`. Members of a
  plain ``enum.Enum`` only support ``==``, ``!=`` and ``.value``; converting
  one to a number is a compile error that says to use ``IntEnum``.
* The PyCimba verbs (``cb.hold``, ``cb.now``, ``cb.spawn``, …),
  :mod:`cimba.random`, entity methods and input reads.
* **Model functions**: methods decorated with ``@cb.function``, called
  like methods (``self.reorder(level)``, ``self.policy.quantity(x)``). They
  are compiled with their class, can be overridden by subclasses (the
  model's actual class decides which one runs), and can block. Parameters and
  the return value must be annotated:

.. code-block:: python

   class Facility(cb.Model):
       base_stock: cb.Param[float] = 100.0
       on_hand: float = 0.0

       @cb.function
       def reorder_quantity(self) -> float:
           return max(0.0, self.base_stock - self.on_hand)

       @cb.process
       def replenish(self):
           while True:
               cb.hold(1.0)
               quantity = self.reorder_quantity()

* **Plain helper functions** compiled with ``numba.njit`` at module level,
  for logic that doesn't belong to a model (they may take a model view as an
  argument).

Functions and helpers may call blocking verbs too. Processes are stackful, so
a ``cb.hold`` inside one suspends the calling process. Hooks and events are not
processes and cannot wait: there, a verb that would wait (``cb.hold``, a
``get`` from an empty store, a ``wait_until`` whose predicate is false) fails
the trial with a reason such as ``"plant.line: get() would wait for an item
outside a process"``. Verbs that complete at once, like a ``put`` with room,
work anywhere.

What you can't use
------------------

* Arbitrary Python objects, dicts of objects, classes, ``try``/``except``,
  generators, f-strings or string building. ``cb.log`` messages must be
  string literals.
* Undecorated methods of your model (``self.helper()``). Decorate them with
  ``@cb.function``; the compile error tells you so.
* Host-side libraries (pandas, SciPy, your database client).
* Changing a global after the first run and expecting the model to see it.
  Globals are compiled in; pass changing values as ``Param`` fields.

Keep variable types stable
--------------------------

Numba infers one type per local variable. If a variable holds an ``int`` in
one branch and a ``float`` in another, or a Python ``int`` and later a NumPy
``int64``, compilation can fail with a unification error. Initialize
variables with the type they'll keep:

.. code-block:: python

   chosen = np.int64(0)         # later assigned from np.int64(index)
   shortest = 1_000_000
   total = 0.0                  # not 0, if you'll add floats to it

When compilation fails
----------------------

A compile error is raised from ``run()`` as ``ModelCompileError``, naming the
file, line, class and method:

.. code-block:: text

   cimba.compiler.classes.ModelCompileError: models.py:42: Box.fill: 'helper'

The underlying Numba message follows. Common causes are calling a method
that isn't a ``@cb.function``, passing the wrong number or type of arguments
to one, using an unsupported Python feature, and type unification. Fix the method and run again. Nothing is cached for a class that
failed to compile.

Calling verbs outside a trial
-----------------------------

Verbs, entity methods and input reads only mean something inside a trial.
Called from ordinary Python, they raise ``NotInCompiledCode`` (or
``RuntimeError`` for :mod:`cimba.random`) with an explanation. For random
numbers on the host, before or after a run, use
``numpy.random.default_rng(seed)``.

Compilation cost
----------------

The first run that needs a class compiles it. Compilation time depends on
the number and complexity of its methods. The cache key is the class
alone. Rewiring the tree, resizing a list, changing parameters, sweeping or
binding a different input source all reuse the same compiled class.

``results.meta.compile`` reports the number of classes compiled in this
run and the time spent preparing the selected trees. ``cb.cache_info()``
describes the process-wide cache. ``cb.clear_cache()`` clears that lookup
table. Experiments that already hold compiled code can keep using it.
