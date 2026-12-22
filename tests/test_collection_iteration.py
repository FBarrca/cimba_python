"""``for item in self.items`` over every kind of model list.

Each loop runs next to ``for i in range(len(self.items))`` and must see the
same items.
"""

import cimba as cb
import pytest


class Drink(cb.Model):
    price: cb.Param[float] = 1.0
    sold: cb.Output[int] = 0

    @cb.function
    def cost(self, amount: int) -> float:
        return self.price * amount


class Beer(Drink):
    deposit: float = 0.25

    @cb.function
    def cost(self, amount: int) -> float:
        return (self.price + self.deposit) * amount


class Wine(Drink):
    @cb.function
    def cost(self, amount: int) -> float:
        return self.price * amount + 100.0


class Bar(cb.Model):
    drinks: list[Drink]
    looped: cb.Array[float] = cb.Array(8)
    indexed: cb.Array[float] = cb.Array(8)
    steps: cb.Output[int] = 0
    mismatches: cb.Output[int] = 0
    total: cb.Output[float] = 0.0

    @cb.on_end
    def check(self):
        for drink in self.drinks:
            self.looped[self.steps] = drink.cost(2)
            drink.sold += 1
            self.steps += 1
        for i in range(len(self.drinks)):
            self.indexed[i] = self.drinks[i].cost(2)
        for i in range(len(self.looped)):
            self.mismatches += self.looped[i] != self.indexed[i]
            self.total += self.looped[i]


@pytest.mark.parametrize("prices, expected", [
    ((), 0.0),
    (((Drink, 1.0),), 2.0),
    (((Drink, 1.0), (Beer, 2.0), (Wine, 3.0), (Beer, 4.0)), 121.0),
])
def test_owned_models_dispatch_like_the_index_loop(prices, expected):
    bar = Bar()
    bar.drinks = []
    for kind, price in prices:
        drink = kind()
        drink.price = price
        bar.drinks.append(drink)
    result = cb.Experiment(bar, replications=2).run(workers=1)
    assert result[bar].steps.values.tolist() == [[len(prices)] * 2]
    assert result[bar].mismatches.values.tolist() == [[0, 0]]
    assert result[bar].total.values.tolist() == [[expected] * 2]
    for drink in bar.drinks:
        assert result[drink].sold.values.tolist() == [[1, 1]]


class Shelf(cb.Model):
    drinks: list[Drink]
    chosen: list[cb.Ref[Drink]]
    looped: cb.Output[int] = 0
    indexed: cb.Output[int] = 0
    missing: cb.Output[int] = 0
    cost: cb.Output[float] = 0.0

    @cb.on_end
    def check(self):
        place = 1
        for drink in self.chosen:
            if drink is None:
                self.missing += 1
            else:
                self.looped += place
                self.cost += drink.cost(1)
            place *= 10
        place = 1
        for i in range(len(self.chosen)):
            if self.chosen[i] is not None:
                self.indexed += place
            place *= 10


@pytest.mark.parametrize("picks, present, missing, cost", [
    ([], 0, 0, 0.0),
    ([0, 1, 0], 111, 0, 3.25),
    ([None, 1, None, 0], 1010, 2, 2.25),
    ([None], 0, 1, 0.0),
])
def test_references_and_none_items(picks, present, missing, cost):
    shelf = Shelf()
    shelf.drinks = [Drink(), Beer()]
    shelf.chosen = [None if pick is None else shelf.drinks[pick] for pick in picks]
    result = cb.Experiment(shelf).run(workers=1)[shelf]
    assert result.looped.values.tolist() == [[present]]
    assert result.indexed.values.tolist() == [[present]]
    assert result.missing.values.tolist() == [[missing]]
    assert result.cost.values.tolist() == [[cost]]


class Pools(cb.Model):
    small: cb.Resource = cb.Resource(capacity=2)
    large: cb.Resource = cb.Resource(capacity=5)
    orders: cb.Store[int] = cb.Store()
    returns: cb.Store[int] = cb.Store()
    tanks: list[cb.Ref[cb.Container]]
    tank: cb.Container = cb.Container(7)
    resources: list[cb.Ref[cb.Resource]]
    stores: list[cb.Ref[cb.Store[int]]]
    looped: cb.Output[int] = 0
    indexed: cb.Output[int] = 0
    finished: cb.Output[float] = 0.0

    @cb.process
    def work(self):
        for resource in self.resources:
            # The loop survives a wait in its body
            resource.acquire()
            cb.hold(1.0)
            self.looped = self.looped * 10 + int(resource.available())
        for i in range(len(self.resources)):
            self.indexed = self.indexed * 10 + int(self.resources[i].available())
        for tank in self.tanks:
            tank.get(3)
        for number, store in enumerate(self.stores):
            store.put(number + 40)
        self.finished = cb.now()

    @cb.on_end
    def check(self):
        self.looped = self.looped * 10 + int(self.tank.level())
        self.indexed = self.indexed * 10 + int(self.tank.level())
        for store in self.stores:
            self.looped += 1000 * int(store.length())
        for i in range(len(self.stores)):
            self.indexed += 1000 * int(self.stores[i].length())


def test_entity_references():
    model = Pools()
    model.resources = [model.small, model.large]
    model.tanks = [model.tank]
    model.stores = [model.orders, model.returns, model.orders]
    result = cb.Experiment(model).run(workers=1)[model]
    assert result.finished.values.tolist() == [[2.0]]
    assert result.looped.values.tolist() == [[144 + 1000 * 5]]
    assert result.indexed.values.tolist() == [[144 + 1000 * 5]]


class Combined(cb.Model):
    drinks: list[Drink]
    chosen: list[cb.Ref[Drink]]
    pools: list[cb.Ref[cb.Resource]]
    amounts: cb.Array[int] = cb.Array([2, 3, 4])
    desk: cb.Resource = cb.Resource(capacity=6)
    enumerated: cb.Output[float] = 0.0
    zipped: cb.Output[float] = 0.0
    pairs: cb.Output[int] = 0
    same: cb.Output[int] = 0

    @cb.on_end
    def check(self):
        for number, drink in enumerate(self.drinks, 1):
            self.enumerated += number * drink.cost(1)
        for drink, amount, pool in zip(self.drinks, self.amounts, self.pools):
            self.zipped += drink.cost(amount) + int(pool.capacity())
        # Two loops over one list keep separate positions
        for outer in self.drinks:
            for inner in self.drinks:
                self.pairs += 1
                self.same += outer.price == inner.price
        for number, drink in enumerate(self.chosen):
            if drink is None:
                self.pairs += 100 * number


def test_enumerate_zip_and_nested_loops():
    model = Combined()
    model.drinks = [Drink(), Beer(), Wine()]
    for price, drink in enumerate(model.drinks, 1):
        drink.price = float(price)
    model.chosen = [model.drinks[2], None]
    model.pools = [model.desk, model.desk]      # zip stops at the shortest
    result = cb.Experiment(model).run(workers=1)[model]
    assert result.enumerated.values.tolist() == [[1 * 1.0 + 2 * 2.25 + 3 * 103.0]]
    assert result.zipped.values.tolist() == [[2 * 1.0 + 6 + 3 * 2.25 + 6]]
    assert result.pairs.values.tolist() == [[9 + 100]]
    assert result.same.values.tolist() == [[3]]


class Early(cb.Model):
    drinks: list[Drink]
    seen: cb.Output[int] = 0
    completed: cb.Output[int] = 0

    @cb.on_end
    def check(self):
        for drink in self.drinks:
            if drink.price > 2.0:
                break
            if drink.price > 1.0:
                continue
            self.seen += 1
        else:
            self.completed = 1


def test_break_continue_and_swept_lengths():
    prices = ([1.0, 2.0, 1.0], [1.0, 3.0, 1.0], [])
    options = []
    for option in prices:
        drinks = [Drink() for _ in option]
        for drink, price in zip(drinks, option):
            drink.price = price
        options.append(drinks)
    model = Early()
    model.drinks = cb.sweep(*options)
    result = cb.Experiment(model).run(workers=1)[model]
    assert result.seen.values.ravel().tolist() == [2, 1, 0]
    assert result.completed.values.ravel().tolist() == [1, 0, 1]
