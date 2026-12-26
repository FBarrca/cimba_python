"""Checks for the deliveries tutorial."""

import numpy as np
import pytest

import cimba as cb

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial import deliveries as d  # noqa: E402


NEAR, FAR = (int(np.flatnonzero(d.BLOCKS == block)[0]) for block in (67, 74))


class Choice(d.Deliveries):
    """The chapter's example: 16:10, an idle truck in block 66 and two stores that may call."""

    end: cb.Output[int]
    near: cb.Output[float]
    far: cb.Output[float]

    @cb.process
    def operate(self):
        self.fleet = 1
        self.place[0] = 66
        for s in range(d.STORES):
            self.stock[s] = 60
        self.stock[NEAR] = 6
        self.stock[FAR] = 5
        self.dispatch(98)
        self.end = self.place[0]
        self.near = self.worth(NEAR, 1) if self.chance[NEAR] > 0 else 0.0
        self.far = self.worth(FAR, 3)


class Audit(d.Deliveries):
    """Count the cases again at the end of the week."""

    missing: cb.Output[int]

    @cb.function
    def report(self) -> None:
        for s in range(d.STORES):
            self.missing += d.OPENING[s] - self.stock[s]
        self.missing += d.TOTE * self.delivered - (self.wanted - self.lost)


def one(net):
    return cb.Experiment(net, replications=1, seed=1).run(on_failure="raise")[net]


def settings(net, **values):
    for name, value in values.items():
        setattr(net, name, value)
    return net


def test_store_addresses_and_map_routes():
    assert len(set(d.BLOCKS)) == d.STORES == 64
    assert min(d.BLOCKS) >= 0 and max(d.BLOCKS) < d.SIDE**2
    assert d.DEPOT not in d.BLOCKS
    assert 67 in d.BLOCKS and 74 in d.BLOCKS
    net = d.Deliveries()
    assert net.distance(66, 67) == 1
    assert net.distance(66, 74) == 3
    assert [net.toward(b, 74) for b in (66, 76, 75)] == [76, 75, 74]


def test_the_worked_example_matches_a_count_of_past_days():
    def by_hand(gap, store, km):
        """Score each past day on its own and take the average."""
        scores = []
        for day in d.PAST[:-1, 98:104, store].cumsum(axis=1):
            late = np.flatnonzero(day >= gap)
            scores.append(0.5 * (20 - km - late[0] - 1) if late.size else -0.85 * km)
        return np.mean(scores)

    result = one(settings(Choice(), odds=True))
    assert result.near.values.item() == pytest.approx(by_hand(3, NEAR, 1))
    assert result.far.values.item() == pytest.approx(by_hand(2, FAR, 3))


def test_the_worked_example_sends_the_truck_where_the_chapter_says():
    rows = (dict(ahead=0), {}, dict(buffer=0.5), dict(buffer=3.0), dict(odds=True))
    results = [one(settings(Choice(), **row)) for row in rows]
    assert [r.end.values.item() for r in results] == [66, 76, 76, 67, 76]  # 76 leads to 74
    assert [round(r.near.values.item(), 2) for r in results[1:]] == [0, 6.5, 9, 2.92]
    assert [round(r.far.values.item(), 2) for r in results[1:]] == [6.5, 7, 8, 6.15]


def test_the_history_runs_on_past_closing_time():
    late = d.SO_FAR[7, d.DAY + 3] - d.SO_FAR[7, d.DAY - 2]
    np.testing.assert_array_equal(late, d.PAST[7, -2:].sum(axis=0) + d.PAST[8, :3].sum(axis=0))


def test_only_a_lookahead_drives_early_and_the_bill_covers_it():
    rows = [d.WAIT, d.FORECAST, d.BUFFERED, d.ODDS]
    results = d.run(rows, weeks=3, seed=5)
    assert (results.early_km.values[0] == 0).all()
    assert (results.early_km.values[1:] > 0).all()
    assert (results.km.values > results.early_km.values).all()
    assert (results.fill.values > 0.9).all() and (results.fill.values <= 1).all()
    fixed = d.FLEET * d.PER_TRUCK + d.PER_KM * results.km.values + d.PER_CASE * results.cases.values
    np.testing.assert_allclose(results.cost.values,
                               fixed + results.wait_cost.values + results.loss_cost.values)


def test_no_case_appears_or_disappears():
    for row in (d.WAIT, d.ODDS):
        assert one(settings(Audit(), **row)).missing.values.item() == 0


def test_a_huge_buffer_is_no_better_than_no_list_at_all():
    """With every store on the list, trucks have no reason to leave where they are."""
    results = d.run([d.FORECAST, d.BUFFERED, dict(ahead=9, buffer=50.0)], weeks=6, seed=6)
    early, cost = results.early_km.mean(), results.cost.mean()
    assert early[2] < early[1]
    assert cost[2] > max(cost[0], cost[1])


def test_bad_weeks_average_the_most_expensive_tenth():
    results = d.run([d.WAIT, d.ODDS], weeks=10, seed=7)
    np.testing.assert_allclose(d.bad_weeks(results), results.cost.values.max(axis=1))


def test_the_report_names_every_row(capsys):
    d.report(["Wait", "Look"], d.run([d.WAIT, d.FORECAST], weeks=2, seed=8))
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines[1:]] == ["Wait", "Look"]
    assert "±" not in lines[1] and "±" in lines[2]


def test_capacity_comparison_pairs_each_policy_with_one_extra_truck(capsys):
    results = d.slack(weeks=2)
    assert results.cost.values.shape == (8, 2)
    np.testing.assert_allclose(results.loss_cost.values, results.lost_cases.values * d.PER_LOST)
    operating = (results.wait_cost.values + results.loss_cost.values
                 + d.PER_KM * results.km.values + d.PER_CASE * results.cases.values)
    fixed = (results.cost.values - operating).mean(axis=1)
    np.testing.assert_allclose(fixed, [12 * d.PER_TRUCK, 13 * d.PER_TRUCK] * 4)
    output = capsys.readouterr().out
    for value in (operating[::2] - operating[1::2]).mean(axis=1):
        assert f"{value:.2f} ±" in output
