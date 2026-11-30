"""Compare scalar/bulk capture and short/long calendar arithmetic in one process."""
import json
from time import perf_counter
import cimba as cb
from cimba.calendars import WorkingCalendar


class CaptureBench(cb.Model):
    bulk: bool = False
    count: int = 1_000_000
    rows: cb.Dataset
    @cb.process
    def run(self):
        for i in range(self.count):
            if self.bulk:
                self.rows.record_many((1., 2., 3., 4., 5., 6., 7., 8., 9.))
            else:
                for x in (1., 2., 3., 4., 5., 6., 7., 8., 9.):
                    self.rows.record(x)


class CalendarBench(cb.Model):
    calendar: WorkingCalendar
    duration: float = 3600.0
    result: cb.Output[float]
    @cb.process
    def run(self):
        end = 0.0
        for i in range(100_000):
            end = self.calendar.add_work(float(i), self.duration)
        self.result = end


def main():
    model = CaptureBench()
    model.rows = cb.Dataset()
    model.rows.capture()
    experiment = cb.Experiment(model)
    measurements = []
    experiment.run(workers=1)
    for bulk in (False, True):
        for repeat in range(5):
            t = perf_counter()
            result = experiment.run(workers=1, bindings={(model, 'bulk'): bulk})
            measurements.append(dict(kind='capture', bulk=bulk, repeat=repeat,
                    total=perf_counter()-t, native=result.meta['native_wall_time'],
                    cpu=result.meta['native_cpu_time']))
    model = CalendarBench()
    model.calendar = WorkingCalendar.from_intervals([(9*3600+d*86400,17*3600+d*86400) for d in range(5)])
    experiment = cb.Experiment(model)
    experiment.run(workers=1)
    for duration in (3600.0, 1e9):
        for repeat in range(5):
            result = experiment.run(workers=1, bindings={(model, 'duration'): duration})
            measurements.append(dict(kind='calendar', duration=duration, repeat=repeat,
                    native=result.meta['native_wall_time']))
    print(json.dumps(measurements, indent=2))


if __name__ == '__main__':
    main()
