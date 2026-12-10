"""Bounded replay of the first two days, including the known precipitation gap."""

from pathlib import Path

import lps53_detect as detector


def first_two_days(*args):
    # Validate complete source axes before limiting the memory footprint.
    vort, precip, surface = original_open(*args)
    times = vort.time.isel(time=slice(0, 48))
    # The historical detector explicitly restores missing rain at hours 0..6.
    return vort.sel(time=times), precip.reindex(time=times), surface.sel(time=times)


if __name__ == "__main__":
    original_open = detector.open_hourly_inputs
    detector.open_hourly_inputs = first_two_days
    detector.main()
