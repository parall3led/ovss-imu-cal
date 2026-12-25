# Working on this repo

Measures an IMU's noise from a recording of it lying still, and writes the values a visual-inertial filter needs.
Start with [README.md](README.md).

## Checks
```bash
pip install -e '.[dev,plot]'
pytest -q                     # seconds, Python 3.10 to 3.12
```

## Rules
- NumPy is the only required dependency. Matplotlib stays optional, for `--plot`. No ROS and no camera library.
- **Never report a bound as a measurement.** When a recording can't show a random walk, the output says `UPPER BOUND`.
- The default output is the noise as measured. `--for filter` adds the margin (white noise ×2, random walk ×10).
  Keep the two apart, and don't raise the margin without a real run that needs it: larger ones made D455 runs diverge.
- Recordings get cut short. The reader must survive a truncated last record, and skip image records.
- Bumps, gaps and warm-up are cut out before fitting. A new rule for that needs a test with the problem injected.
- Check a change to the fit against simulated noise with known values, and against the RPNG D455 curve in `tests/data`.
  Keep that data's attribution.

## What counts as done
- No real D455 capture has been through the whole tool yet. Say so until one has, then record it in the README.
- End with what changed, which checks ran, and what was not tested.
- Commits are authored by the person you're working for, under their own GitHub account. Only Mark's go under parall3led.
  Before your first commit, `gh api user --jq .login` shows whose session this is. Set `git config user.name` and `user.email` to match.
  If you can't tell, ask. No co-author trailers.
