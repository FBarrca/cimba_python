"""Deterministic periodic working-time arithmetic for compiled models.

All times are elapsed seconds in a caller-defined coordinate system. Convert
civil times, time zones and holidays to intervals before constructing a calendar.
"""

import math

from cimba.modeling import Array, Model, function


class WorkingCalendar(Model):
    """Non-overlapping working intervals repeated every ``period`` seconds."""

    begin: Array[float]
    end: Array[float]
    cumulative: Array[float]
    period: float = 604800.0

    @classmethod
    def from_intervals(cls, intervals, *, period=604800.0):
        if not math.isfinite(period) or period <= 0:
            raise ValueError("period must be finite and positive")
        intervals = sorted((float(a), float(b)) for a, b in intervals)
        if not intervals:
            raise ValueError("calendar needs at least one working interval")
        cumulative = [0.0]
        previous = 0.0
        for a, b in intervals:
            if not (math.isfinite(a) and math.isfinite(b) and previous <= a < b <= period):
                raise ValueError("intervals must be finite, disjoint and inside the period")
            cumulative.append(cumulative[-1] + b - a)
            previous = b
        result = cls()
        result.begin = Array([a for a, _ in intervals])
        result.end = Array([b for _, b in intervals])
        result.cumulative = Array(cumulative)
        result.period = float(period)
        return result

    @function
    def shift(self, when: float) -> int:
        pos = when % self.period
        lo, hi = 0, len(self.end)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.end[mid] <= pos:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @function
    def next_available(self, when: float) -> float:
        if not math.isfinite(when):
            raise ValueError("time must be finite")
        cycle = math.floor(when / self.period) * self.period
        i = self.shift(when)
        if i == len(self.end):
            return cycle + self.period + self.begin[0]
        return max(when, cycle + self.begin[i])

    @function
    def add_work(self, when: float, duration: float) -> float:
        if not math.isfinite(when) or not math.isfinite(duration) or duration < 0:
            raise ValueError("time must be finite and duration finite and nonnegative")
        cycle = math.floor(when / self.period) * self.period
        i = self.shift(when)
        if i == len(self.end):
            i = 0
            cycle += self.period
        start = max(when, cycle + self.begin[i])
        if duration <= cycle + self.end[i] - start:
            return start + duration
        # Preserve subtraction within the first interval; skip whole periods
        # using prefix totals, then binary-search the finishing interval.
        duration -= cycle + self.end[i] - start
        target = self.cumulative[i + 1] + duration
        total = self.cumulative[len(self.end)]
        if target > total:
            cycles = math.ceil(target / total) - 1
            cycle += cycles * self.period
            target -= cycles * total
        lo, hi = 1, len(self.cumulative)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.cumulative[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        j = lo - 1
        return cycle + self.begin[j] + target - self.cumulative[j]

    @function
    def work_before(self, when: float) -> float:
        if not math.isfinite(when):
            raise ValueError("time must be finite")
        cycle = math.floor(when / self.period)
        pos = when % self.period
        i = self.shift(when)
        total = cycle * self.cumulative[len(self.end)] + self.cumulative[i]
        if i < len(self.end):
            total += max(0.0, pos - self.begin[i])
        return total

    @function
    def work_between(self, start: float, end: float) -> float:
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("expected finite start <= end")
        return self.work_before(end) - self.work_before(start)
