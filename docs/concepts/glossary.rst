Glossary
========

.. glossary::
   :sorted:

   Model
      A subclass of :class:`cimba.Model` describing one part of the system:
      its fields and its behavior. The model passed to an experiment is the
      *root*; models contain other models.

   Static instance
      A model instance that is part of the tree built before the experiment.
      It exists for the whole trial.

   Dynamic instance
      A model instance created during a trial with ``cb.spawn`` and removed
      with ``cb.release``. It can hold values, references, inputs and
      behavior, but no entities or children.

   Field
      A typed, per-instance value declared by an annotation on a model class.
      A plain ``float``, ``int`` or ``bool`` field (``on_hand: float = 0.0``)
      starts from its value in every trial and compiled code may change it.

   Param
      ``cb.Param[T]``: a value fixed for a trial. It can be swept or optimized.

   Decision
      A range of allowed values for a ``Param``, assigned with
      ``cb.decision``. Each decision object is one dimension of an
      optimization search.

   Objective
      The function an optimization scores each trial with. The study
      minimizes or maximizes its expected value.

   Generation
      One round of differential evolution: a challenger for every population
      member, evaluated together as one batch.

   Batch
      The trials of many candidates run by one call to the native runner.

   Finalist
      One of the best candidates of a search, re-run on fresh seeds before the
      answer is chosen.

   Estimation seeds
      Seeds used only to estimate the chosen answer, so the reported
      estimate isn't flattered by the search's luck.

   Output
      ``cb.Output[T]``: a field whose value at the end of each trial is
      collected as :term:`Samples`.

   Ref
      ``cb.Ref[M]``: a reference to another model instance in the tree.

   Collection
      A ``list[M]`` (owned children) or ``list[cb.Ref[M]]`` (references)
      field.

   Entity
      A native synchronization object: ``Container``,
      ``FractionalContainer``, ``Store``, ``PriorityStore``, ``Resource``,
      ``Condition`` or ``Dataset``.

   Process
      A method decorated with ``@cb.process``, running as a stackful
      coroutine in simulated time. It can block anywhere.

   Hook
      A method decorated with ``@cb.on_start`` (before processes) or
      ``@cb.on_end`` (after the event loop). Static hooks run bottom-up.

   Predicate
      A ``@cb.predicate`` method returning a bool, used with
      ``Condition.wait_until``.

   Function
      A ``@cb.function`` method with annotated parameters, callable from
      compiled code like a method. Subclasses may override it; the model's
      actual class decides which implementation runs.

   Model sweep
      A sweep of a child model field over several model objects. Each option
      gets its own model tree, and each design point's trials contain only
      its option. Used to compare policies.

   Event
      A ``@cb.event`` method run once at a time scheduled with
      ``cb.schedule``.

   Signal
      (1) The integer a blocking call returns to explain why the process
      resumed: ``0`` success, ``-1`` preempted, ``-2`` interrupted, positive
      values user-defined. (2) :class:`cimba.Signal`, the result object for
      a captured entity.

   Input
      A ``cb.Input[T]`` field supplies a sequence or a prediction. A sequence
      advances by one value with ``next()`` or several with ``fill(array)``.

   Series
      ``cb.Series[T]``: time-indexed real-world values in fixed-width
      buckets, read with ``now()`` or ``at(t)``.

   IndexedInput
      ``cb.IndexedInput[T]`` supplies a stable value for each dense case
      index, read with ``x[case_id]`` in any order.

   Source
      What supplies an input's values. Bind a distribution (``inputs.dist``),
      a fixed path (``inputs.trace``), a path prepared by a Python function
      (``inputs.generated``) or a fitted predictor (``inputs.sklearn``).
      See :doc:`inputs` for examples.

   Prediction
      A model evaluation using the current trial's features. Use ``predict``
      for one value, ``predict_into`` for a vector or ``predict_proba`` for
      class probabilities. See :doc:`predictions`.

   Realization
      One replication's consumed values, or recorded predictions, frozen as
      a source by ``InputRecord.realization``. A replayed prediction must
      match its recorded request exactly.

   Input stream
      The random stream a distribution or generator uses in one trial.
      PyCimba derives it from the trial seed and the input's path or tag.

   Exhaustion policy
      What happens when a finite source runs out. Traces and generated
      paths support ``fail``, ``wrap`` and ``end_trial``. A prefix-stable
      generator can also use ``extend``.

   Prefix stability
      The property that a source generating *2n* values from a stream yields
      the same first *n* values as generating *n*. It makes transparent
      extension exact.

   Provenance
      The ``describe()`` record of which source produced an input's values:
      method, parameters and data fingerprints. Stored in the results.

   Sweep
      A design axis created with ``cb.sweep`` (independent) or ``cb.sweeps``
      (linked), assigned to a ``Param``, a distribution parameter, an input
      or a child model.

   Design point
      One configuration: a combination of sweep values in an experiment or
      one candidate's decision values in an optimization batch.

   Replication
      One independent repetition of a design point, with its own seed.

   Trial
      One design point × one replication: a complete, independent
      simulation run and the unit of parallel work.

   Window
      :class:`cimba.Window`: warmup, measurement duration and cooldown, or
      run-until-idle.

   Common random numbers
      CRN. The default seeding, where replication *r* uses the same seed at
      every design point, so comparisons between points are paired.

   Capture
      Keeping the raw history of an entity, enabled with ``entity.capture()``
      before the run.

   Samples
      :class:`cimba.Samples`: one output across the design, a read-only
      ``(points, replications)`` array.

   Results
      :class:`cimba.Results`: the immutable outcome of a run, indexed by
      model object.

   Canonical path
      A label such as ``network.facilities[2].demand`` identifying an
      instance or field. Used in messages, descriptions, native names and
      stream identity; never used for addressing.

   Host
      The ordinary Python process where you configure models and analyze
      results, as opposed to the compiled trial code.
