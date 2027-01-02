"""Retry only a timed-out dispatch. Accept only the original solver's optimal result."""

import functools, os, time


def enable(module):
    cls = module.Planner
    original = cls.solve
    if getattr(original, "retry_timeout", False):
        return

    @functools.wraps(original)
    def solve(self, t, *args, **kwargs):
        # HiGHS retains elapsed time across solves of a reused solver.
        # Apply the same per-attempt allowance to both LP and MILP.
        for seconds in (module.SOLVER_TIME_LIMIT_SECONDS, 30.0, 120.0):
            for integer in (False, True):
                entry = self.models.get((t, integer))
                if entry is not None:
                    solver = entry["solver"]
                    solver.setOptionValue("time_limit", solver.getRunTime() + seconds)
            try:
                return original(self, t, *args, **kwargs)
            except RuntimeError as err:
                if "HighsModelStatus.kTimeLimit" not in str(err) or seconds == 120.0:
                    raise
                print(
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    "HiGHS timeout, retry",
                    os.getpid(),
                    module.__name__,
                    t,
                    seconds,
                    flush=True,
                )

    solve.retry_timeout = True
    cls.solve = solve
