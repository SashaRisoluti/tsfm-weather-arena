"""STEPS ensemble nowcast from pySTEPS, the reference radar nowcast.

The motion field comes from Lucas-Kanade optical flow on the last three
frames; STEPS moves the rain along it, lets each spatial scale decay at its
own rate and adds stochastic noise, in decibels of the rain rate as in the
pySTEPS examples. Members are turned into the common quantiles. Cells fed
from outside the region keep their last value, as in the extrapolation
nowcast. Needs the ``nowcast`` dependency group (Linux or macOS: pySTEPS is
only published as source and needs a C compiler).
"""

import contextlib
import io
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import ClassVar

import numpy as np
import xarray as xr

from arena.eval.quantiles import from_ensemble
from arena.models.base import check_context, lead_coord, point_quantiles

_STEP = timedelta(minutes=15)
# mm/h: lighter rates count as dry, as in the extrapolation nowcast.
_RAIN = 0.1
_ZERO_DB = -15.0
# Lucas-Kanade and an order-2 autoregression both use the last three frames.
_FRAMES = 3
_KM_PER_DEGREE = 111.2


class StepsNowcast:
    name: ClassVar[str] = "pysteps"

    def __init__(self, members: int = 24, seed: int = 2026) -> None:
        self.members = members
        self.seed = seed

    def fit(self, history: xr.DataArray) -> None:
        """Nothing to fit."""

    def predict(
        self,
        context: xr.DataArray,
        covariates: xr.DataArray | None,
        issue_time: datetime,
        leads: Sequence[timedelta],
    ) -> xr.DataArray:
        from pysteps.motion.lucaskanade import dense_lucaskanade
        from pysteps.nowcasts import steps
        from pysteps.utils.transformation import dB_transform

        check_context(context, issue_time)
        if set(context.dims) != {"time", "latitude", "longitude"}:
            raise ValueError("pysteps needs a gridded context")
        frames = context.transpose("time", "latitude", "longitude")
        frames = frames.isel(time=slice(-_FRAMES, None))
        gaps = np.diff(frames.time.values)
        if frames.sizes["time"] < _FRAMES or (gaps != np.timedelta64(_STEP)).any():
            raise ValueError(f"pysteps needs the last {_FRAMES} 15-minute frames")
        if any(lead < _STEP or lead % _STEP for lead in leads):
            raise ValueError("pysteps leads must be whole 15-minute steps")
        ahead = [lead // _STEP for lead in leads]

        rain = np.nan_to_num(frames.values)
        coords = {
            "lead": lead_coord(leads),
            "latitude": frames.latitude,
            "longitude": frames.longitude,
        }
        if rain.max() < _RAIN:
            dry = np.zeros((len(leads), *rain.shape[1:]))
            return point_quantiles(xr.DataArray(dry, dims=tuple(coords), coords=coords))

        lat = frames.latitude.values
        km_north = float(np.diff(lat).mean()) * _KM_PER_DEGREE
        km_east = km_north * np.cos(np.radians(lat.mean()))
        db, meta = dB_transform(rain, threshold=_RAIN, zerovalue=_ZERO_DB)
        with contextlib.redirect_stdout(io.StringIO()):  # pySTEPS prints its settings
            velocity = dense_lucaskanade(db, verbose=False)
            members = steps.forecast(
                db,
                velocity,
                max(ahead),
                n_ens_members=self.members,
                precip_thr=meta["threshold"],
                # pySTEPS assumes square cells; the mean side is close enough
                # for its perturbation parameters.
                kmperpixel=(km_north + km_east) / 2,
                timestep=_STEP // timedelta(minutes=1),
                seed=self.seed,
            )
        rates = dB_transform(members, threshold=meta["threshold"], inverse=True)[0]
        rates = rates[:, [k - 1 for k in ahead]]
        rates = np.where(np.isnan(rates), rain[-1], rates)
        out = xr.DataArray(rates, dims=("member", *coords), coords=coords)
        return from_ensemble(out).transpose("quantile", "lead", "latitude", "longitude")
