.. _des-and-dts:

Why we chose DES
================

In :doc:`sequential decision analytics <../tutorial/sequential_decision_analytics>`,
we compare policies by simulating what happens after each decision. That is
the role of the transition function. It takes the current state, the decision
and the new information, and returns the next state:

.. math::

   S_{t+1} = S^M(S_t, x_t, W_{t+1}).

The equation is short, but the code behind it may not be. Powell notes that in
complex systems the transition function "may require many thousands of lines of
code". [#powell]_ PyCimba uses discrete-event simulation (DES) to make that
code easier to write.

Different time steps
--------------------

The parts of a real system rarely move at the same pace. An airport may decide
every 15 minutes how many aircraft to send to the runway. Take-offs are two
minutes apart, and the weather changes at random times.

With a single time step, the model has to fit all of these to the same clock.
A long step loses detail in the take-offs. A short step repeats work for the
parts that have not changed.

In DES, the clock moves from one event to the next. Each activity is a
:doc:`process <processes>` that waits for as long as it needs, whether that
time is fixed or random. Changing the pace of one activity does not require a
new time step for the others.

Scheduled decisions and effects
-------------------------------

Decisions rarely take effect at once. Aircraft sent now reach the runway ten
minutes later, and by then the weather may have changed. Several decisions can
be under way at the same time.

In DES, you schedule an effect for the moment it should happen. The engine
keeps it until then and runs it in the right order with everything else.
Decisions work the same way. They can follow a regular calendar, or be made
when something happens, such as a change in the weather.

Together, these two features let you describe each activity on its own. The
engine combines them into the transition from :math:`S_t` to :math:`S_{t+1}`.

.. _fixed-step-loop:

There is room for DTS too
-------------------------

Some problems do not need any of this. If everything in the model happens at
the same regular interval, discrete-time simulation (DTS) is simpler.

PyCimba can run these models as well. Write the time steps as a loop inside
one ``@cb.process``, without calling ``cb.hold()``. The loop is compiled and
schedules no events, so it runs fast. The simulation clock stays at zero, so
keep track of time with the loop counter.

This reservoir releases water once a day and then receives the day's inflow.
The sweep counts the days with too little water for three release amounts,
each over 1,000 simulated years:

.. code-block:: python

   import cimba as cb


   class Reservoir(cb.Model):
       release: cb.Param[float]
       inflow: cb.Input[float] = cb.inputs.dist.gamma(shape=2, scale=5)
       level: float = 50.0
       short_days: cb.Output[int] = 0

       @cb.process
       def run(self):
           for day in range(365):
               if self.level < self.release:
                   self.short_days += 1
               self.level = max(0.0, self.level - self.release)
               self.level = min(100.0, self.level + self.inflow.next())


   reservoir = Reservoir()
   reservoir.release = cb.sweep(8.0, 10.0, 12.0)
   results = cb.Experiment(reservoir, replications=1000, seed=1).run()
   print(results[reservoir].short_days.mean())

The rest of PyCimba works in the same way. You can sweep parameters, run
replications in parallel, :doc:`compare policies <../guides/comparing>` on the
same random inputs and :doc:`optimize their parameters <../guides/optimizing>`.

.. [#powell] W. B. Powell, `Modeling sequential decision problems
   <https://warrenpowell.org/mato/chapter-5/#62-modeling-sequential-decision-problems>`_.
