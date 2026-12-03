from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from arena.eval.quantiles import LEVELS
from arena.models.base import Forecaster
from arena.models.baselines.extrapolation import motion
from arena.models.baselines.steps_nowcast import StepsNowcast

pytest.importorskip("pysteps")
pytest.importorskip("cv2")
from scipy.ndimage import gaussian_filter, shift  # noqa: E402  (pysteps dependency)

ISSUE = datetime(2025, 7, 15, 12, 0)
LEADS = [timedelta(minutes=m) for m in (15, 60, 120)]


def frames(values: np.ndarray, step: str = "15min") -> xr.DataArray:
    times = pd.date_range(end=ISSUE, periods=values.shape[0], freq=step)
    lat = np.round(44.0 + 0.1 * np.arange(values.shape[1]), 6)
    lon = np.round(7.0 + 0.1 * np.arange(values.shape[2]), 6)
    return xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lat, "longitude": lon},
    )


def moving_rain(cells_east_per_step: float, steps: int = 8) -> np.ndarray:
    rng = np.random.default_rng(0)
    base = np.clip(gaussian_filter(rng.normal(size=(60, 120)), 3) * 30, 0, None)
    return np.stack(
        [
            shift(base, (0, cells_east_per_step * t), order=1)[10:50, 20:100]
            for t in range(steps)
        ]
    )


def test_pysteps_is_a_forecaster() -> None:
    assert isinstance(StepsNowcast(), Forecaster)


def test_pysteps_gives_finite_non_negative_quantiles_on_the_grid() -> None:
    out = StepsNowcast(members=8).predict(frames(moving_rain(1.0)), None, ISSUE, LEADS)
    assert out.dims == ("quantile", "lead", "latitude", "longitude")
    np.testing.assert_allclose(out["quantile"].values, LEVELS)
    assert list(out.lead.values) == [np.timedelta64(lead) for lead in LEADS]
    assert out.shape[2:] == (40, 80)
    assert np.isfinite(out.values).all()
    assert (out.values >= 0).all()


def test_pysteps_moves_the_rain_along_its_motion() -> None:
    # Rain moving one cell east per 15 minutes: the ensemble median is
    # further east at two hours than at 15 minutes, and not north or south.
    # (Perturbed members and the median make it lag the exact 8 cells.)
    rain = moving_rain(1.0)
    out = StepsNowcast(members=8).predict(frames(rain), None, ISSUE, LEADS)
    median = out.sel(quantile=0.5, method="nearest").values
    inner = (slice(5, -5), slice(20, -20))  # away from the inflow edge
    first = motion(rain[-1][inner], median[0][inner])
    last = motion(rain[-1][inner], median[-1][inner])
    assert first == (0, 1)
    assert last[0] == 0 and last[1] > first[1]


def test_pysteps_forecasts_no_rain_from_a_dry_context() -> None:
    out = StepsNowcast(members=8).predict(
        frames(np.zeros((8, 40, 80))), None, ISSUE, LEADS
    )
    assert (out.values == 0).all()


def test_pysteps_needs_gridded_15_minute_frames() -> None:
    model = StepsNowcast(members=8)
    hourly = frames(moving_rain(1.0), step="1h")
    with pytest.raises(ValueError, match="15-minute"):
        model.predict(hourly, None, ISSUE, LEADS)
    pixels = frames(moving_rain(1.0)).stack(pixel=("latitude", "longitude"))
    with pytest.raises(ValueError, match="gridded"):
        model.predict(pixels, None, ISSUE, LEADS)
