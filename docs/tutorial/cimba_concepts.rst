Cimba concepts
==============

.. toctree::
   :maxdepth: 1
   :hidden:

   mm1
   cheese
   park
   harbor
   assembly
   inventory
   forecasting
   joint_forecasting
   parcel_forecast
   dispatch_forecast
   rolling_forecast
   delivery_classifier
   rush_orders
   optimization

This section teaches you to build a copy of a system and to ask it questions. It has
three parts, and each part answers a question that the one before leaves open.

.. rubric:: Part 1: How does the system behave?
   :class: page-part

You start with one queue and one server. In each chapter the system gets something that
real systems have: shared resources, customers with patience, weather, a production line.
At the end you replace invented randomness with recorded data.

.. list-table::
   :header-rows: 1
   :widths: 34 20 46
   :class: input-choices

   * - Chapter
     - Example
     - What is new
   * - :doc:`mm1`
     - A queue
     - Models, processes, inputs, and averages you can trust
   * - :doc:`cheese`
     - Mice, rats and a cat
     - Competing for resources, priorities and interruptions
   * - :doc:`park`
     - An amusement park
     - Individual customers who come, wait and give up
   * - :doc:`harbor`
     - A harbor
     - Large models from small parts, and waiting for conditions
   * - :doc:`assembly`
     - An assembly line
     - Looking inside a run, and testing combinations of changes
   * - :doc:`inventory`
     - A supply chain
     - Driving a model with your own data, and checking that data

These six chapters follow the upstream `Cimba C tutorial`_. If you know the C library, you
will recognize most of the models.

.. rubric:: Part 2: What could happen next?
   :class: page-part

Recorded data describe the past. Decisions are about the future, so now the models get
**forecasts**. A forecast can enter a simulation in several ways. The chapters go through
them one at a time, from the simplest to the one that needs the most care:

.. list-table::
   :header-rows: 1
   :widths: 34 20 46
   :class: input-choices

   * - Chapter
     - Example
     - How the forecast is used
   * - :doc:`forecasting`
     - A warehouse
     - Before the run: draw many possible months
   * - :doc:`joint_forecasting`
     - Two depots, one van
     - Before the run: draw two series that belong together
   * - :doc:`parcel_forecast`
     - A parcel depot
     - During the run: ask a fitted model, and add its errors
   * - :doc:`dispatch_forecast`
     - Two delivery trips
     - During the run: predict from a time that only the simulation knows
   * - :doc:`rolling_forecast`
     - The warehouse again
     - During the run: predict again every day, with the newest orders
   * - :doc:`delivery_classifier`
     - A delivery van
     - During the run: let a predicted chance decide what happens
   * - :doc:`rush_orders`
     - A repair shop
     - During the run: let a predicted risk decide what *we do*

Look at the last two rows. In one, a prediction describes the world. In the other it guides
a choice. Keep that difference in mind, because the second section is built on it.

.. rubric:: Part 3: What is the best setting?
   :class: page-part

By then you have tried many thresholds, three or six at a time, always picked by hand.
:doc:`optimization` lets the computer search for the best one.

That is also where this section ends and the next one begins. A search can find the best
setting *of a rule*. But who says that it is the right rule?

For a short, standalone exercise on comparing orders with a sweep,
try :doc:`newsvendor`.

For a precise description of any feature, see :doc:`../concepts/index`.
