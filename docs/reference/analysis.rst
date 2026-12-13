Analysis, random and diagrams
=============================

cimba.analysis
--------------

.. module:: cimba.analysis

.. deprecated:: 0.12
   This entire namespace, including ``check_input``, ``InputCheck`` and
   ``JointInputCheck``, will be removed in 0.13. Use :class:`cimba.Samples`
   for statistics and :doc:`external input diagnostics <../guides/input_models>`.
   See the :doc:`migration guide <../migration>` for replacements.

This section documents 0.12 compatibility. The old summary and comparison
always include intervals and require SciPy. The legacy ``analysis`` extra
also installs statsmodels for diagnostics and fitting.

.. function:: summary(samples, *, confidence=0.95)

   Per design point statistics of a ``(points, replications)`` array (or
   :class:`~cimba.Samples`), ignoring non-finite values. Returns a
   :class:`Summary`.

.. class:: Summary

   Arrays with one entry per design point: ``n``, ``mean``, ``std``
   (sample, ``ddof=1``), ``lower`` and ``upper`` (Student-*t* confidence
   interval for the mean).

.. function:: compare(samples, *, a, b, confidence=0.95)

   Paired comparison of design points ``a`` and ``b``: the mean of
   ``samples[b] - samples[a]`` over replications where both are finite, with
   a Student-*t* interval. Returns a :class:`Comparison`.

.. class:: Comparison

   ``a``, ``b``, ``n`` (pairs used), ``difference``, ``lower``, ``upper``.
   ``nan`` if fewer than two pairs.

.. function:: check_input(source, *, reference, n=4096, seed=0, lags=10)

   Compare a source with a 1-D ``reference`` and return an
   :class:`InputCheck`. A trace uses the full reference array. A distribution
   uses the native replay sampler with ``seed`` and the source's stream tag,
   defaulting to ``"check_input"``. With an explicit tag, pass a trial's
   ``results.seeds[p, r]`` and consumed count to check those same draws.
   Select one set of distribution parameters before checking a sweep.

   An external scenario keeps its configured length and the check uses up
   to ``n`` generated values. For ``bootstrap.joint`` or a named scenario
   group, pass a reference mapping with the same keys or a 2-D array with
   one column per member. The result is a :class:`JointInputCheck`.

.. class:: InputCheck

   ``reference_mean``, ``generated_mean``, ``reference_variance``,
   ``generated_variance``, ``reference_quantiles`` and ``generated_quantiles``
   (5, 25, 50, 75 and 95%), ``reference_acf``/``generated_acf`` and
   ``reference_pacf``/``generated_pacf`` (from lag 0), ``ks_statistic`` and
   ``ks_pvalue`` (two-sample Kolmogorov–Smirnov).

.. class:: JointInputCheck

   ``keys``, ``members`` (one :class:`InputCheck` per member),
   ``reference_correlation`` and ``generated_correlation`` matrices.

cimba.random
------------

.. module:: cimba.random

Distribution draws for **model-internal** randomness in compiled code (routing,
tie-breaking). They use the trial's default stream. For real-world
variability, prefer an input with an ``inputs.dist`` source. Calling these
on the host raises ``RuntimeError``.

.. list-table::
   :header-rows: 1

   * - Function
     - Returns
   * - ``uniform(min=0.0, max=1.0)``
     - float
   * - ``exponential(mean=1.0)``, ``erlang(k, mean)``, ``hypoexponential(means)``,
       ``hyperexponential(means, probabilities)``
     - float
   * - ``normal(mu=0.0, sigma=1.0)``, ``lognormal(m, s)``, ``logistic(m, s)``,
       ``cauchy(mode, scale)``, ``student_t(v, m=0.0, s=1.0)``
     - float
   * - ``gamma(shape, scale=1.0)``, ``beta(a, b, min=0.0, max=1.0)``,
       ``weibull(shape, scale)``, ``pareto(shape, mode)``, ``rayleigh(s)``,
       ``chi_squared(k)``, ``f_dist(a, b)``
     - float
   * - ``triangular(min, mode, max)``, ``pert(min, mode, max)``,
       ``pert_mod(min, mode, max, lambda_)``
     - float
   * - ``bernoulli(p)``
     - bool
   * - ``dice(min, max)``, ``geometric(p)``, ``binomial(n, p)``,
       ``negative_binomial(m, p)``, ``poisson(r)``, ``categorical(probabilities)``
     - int

``categorical(probabilities)`` returns an index into ``probabilities``.

cimba.diagrams
--------------

.. module:: cimba.diagrams

Draw configured models. Nothing is compiled or run, and input sources need
not be bound yet. See :doc:`../guides/diagrams`.

.. function:: structure(model)

   The object tree: one ``"instance"`` node per static model instance
   (labelled ``path: Class``), solid edges to children and list items, dotted
   edges for references. Returns a :class:`Graph`.

.. function:: process_graph(model, *, fields=False, hooks=False)

   Interactions inferred from the source of every process and event,
   resolved against the configured objects. Nodes: processes, entities,
   inputs (with their source), events, and ``new X`` nodes for spawned model
   classes, grouped by model instance and by spawned class. Edges are
   labelled with the operation (``put``, ``get``, ``acquire``, ``release``,
   ``preempt``, ``enqueue``, ``cancel``, ``wait``, ``signal``, ``record``,
   ``next``, ``fill``, ``now``, ``at``, ``index``, ``predict``, ``predict_into``,
   ``predict_proba``, ``spawn``, ``schedule``, and ``write`` with
   ``fields=True``) and point the way things flow. ``hooks=True`` adds
   ``on_start``/``on_end`` hooks as actors. Returns a :class:`Graph`.

.. function:: mermaid(model)

   Shortcut for ``structure(model).to_mermaid()``.

.. class:: Graph

   .. attribute:: nodes

      Tuple of :class:`Node`.

   .. attribute:: edges

      Tuple of :class:`Edge`.

   .. attribute:: groups

      Tuple of :class:`Group`.

   .. method:: node(key)

      The node with that key.

   .. method:: to_mermaid(direction="TD")

      Mermaid ``flowchart`` text (``TD``, ``LR``, …); groups become
      subgraphs.

   .. method:: to_dot(rankdir="TB")

      Graphviz DOT text; groups become clusters (dashed for spawned classes).

   .. method:: topological_order()

      Node keys in flow order; ``ValueError`` if the graph has a cycle.

.. class:: Node

   ``key`` (a canonical path such as ``harbor.facilities.tugs`` or
   ``Ship.voyage``), ``label``, ``kind`` (``instance``, ``process``,
   ``hook``, ``event``, ``entity``, ``input``, ``field`` or ``model``) and
   ``group``.

.. class:: Edge

   ``source``, ``target``, ``label`` and ``style`` (``"solid"`` or
   ``"dotted"``).

.. class:: Group

   ``key``, ``label`` and ``kind`` (``"model"`` or ``"spawned"``).
