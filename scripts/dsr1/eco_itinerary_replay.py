"""Replay observed ECO kettle opportunities on an explicitly supplied home schedule."""
from pathlib import Path
import numpy as np
import pandas as pd

TRAIN = Path("runs/dsr1/c1_adapted_b_20261030")
SOURCE = Path("runs/dsr1/eco_exit_opportunity_20261202")
DEVICES = {1: ("wm_eco_b1m8", 7, "washer"), 2: ("dw_eco_b2m5", 10, "dishwasher")}
HORIZON = 3600
OPPORTUNITY_END = 1800


def normalize_intervals(home_intervals):
    previous = 0
    result = []
    for left, right in home_intervals:
        if any(not isinstance(v, (int, np.integer)) for v in (left, right)):
            raise ValueError("Occupancy endpoints must be integer seconds")
        if not previous <= left < right <= HORIZON:
            raise ValueError("Expected sorted disjoint half-open intervals inside the hour")
        result.append((int(left), int(right)))
        previous = right
    return result


def eligible_scenes():
    exits = pd.read_csv(SOURCE / "exits_devices.csv")
    return exits.query("clock == 'Europe/Zurich' and device == 'kettle' and starts > 0 and mains").copy()


def render_scene(scene_id, home_intervals=((0,1800),)):
    """Render registered local-clock kettle opportunities in the first 30 min; carry running cycles.

    All input events are observations, independent of the schedule. Beyond the registered
    event starts, observed demand stays fixed. Missing kettle observations remain NaN.
    The returned minute means are suitable for output only when physical_minutes is True.
    """
    schedule = normalize_intervals(home_intervals)
    matches = eligible_scenes().query("id == @scene_id")
    if len(matches) != 1:
        raise ValueError(f"Expected one fully metered, kettle-positive training scene: {scene_id}")
    row = matches.iloc[0]
    resource, meter, long_name = DEVICES[int(row.house)]
    q = pd.Timestamp(row.q).value
    episodes = pd.read_csv(SOURCE / "episodes.csv")
    episodes = episodes.query("id == @scene_id and device == 'kettle'").sort_values("offset_s")
    if not episodes.closure_observed.all():
        raise ValueError("Requires both ends of each observed pulse")
    with np.load(SOURCE / "positive_curves.npz") as curves:
        kettle = curves[f"{scene_id}_{meter}_observed_with_gaps"]
        mains = curves[f"{scene_id}_mains"]
        long_meter = curves[f"{scene_id}_long"] if f"{scene_id}_long" in curves else None
    edited = kettle.copy()
    difference = np.zeros(HORIZON)
    timeline = []
    for e in episodes.itertuples():
        start, stop = int(e.offset_s), int(e.offset_s + e.observed_run_s)
        if not 10 <= start < OPPORTUNITY_END or not stop < HORIZON:
            raise ValueError("Event falls outside verified opportunity or closure coverage")
        if not np.isfinite(kettle[start-10:stop+1]).all():
            raise ValueError("Missing pulse context")
        baseline = float(kettle[start-10:start].mean())
        pulse = kettle[start:stop] - baseline
        excess = float(pulse.sum()/3600)
        np.testing.assert_allclose(excess, e.excess_wh, atol=1e-8)
        admitted = any(left <= start < right for left,right in schedule)
        if not admitted:
            edited[start:stop] = baseline
            difference[start:stop] = -pulse
        timeline.append(dict(device="kettle",start_s=start,stop_s=stop,source_id=f"{scene_id}:{meter}:{start}",
                             observed="metered_closed_pulse",action="start_and_finish" if admitted else "block_start",
                             excess_wh=excess,removed_wh=0.0 if admitted else excess))
    manifest = pd.read_csv(TRAIN/resource/"activity_manifest.csv")
    active = manifest[(manifest.end_ns > q) & (manifest.start_ns < q+HORIZON*10**9)]
    long_grid = np.full(HORIZON, np.nan)
    for cycle in active.itertuples():
        with np.load(TRAIN/resource/"activities"/(cycle.activity_id+".npz")) as data:
            w = data["grid_power_w"]
            assert data["grid_start_ns"].tolist() == [cycle.start_ns] and len(w) == cycle.grid_span_s
        offset = int((cycle.start_ns-q)//10**9)
        if offset >= 0:
            raise ValueError("This interface covers ongoing cycles; new-cycle scheduling needs a separate event")
        src = -offset
        length = min(len(w)-src, HORIZON)
        if length <= 0:
            continue
        long_grid[:length] = w[src:src+length]
        timeline.append(dict(device=long_name,start_s=offset,stop_s=offset+len(w),source_id=cycle.activity_id,
                             observed="training_cycle_overlaps_scene",action="continue_original",
                             source_offset_s=src,visible_grid_s=length,visible_grid_wh=float(long_grid[:length].sum()/3600),
                             visible_meter_wh=float(long_meter[:length].sum()/3600) if long_meter is not None else None,
                             removed_wh=0.0))
    total = mains + difference
    minute = total.reshape(60,60).mean(axis=1)
    actual_minute = mains.reshape(60,60).mean(axis=1)
    removed_wh = sum(e["removed_wh"] for e in timeline)
    np.testing.assert_allclose((actual_minute-minute).sum()/60, removed_wh, atol=1e-8)
    np.testing.assert_array_equal(np.isnan(edited), np.isnan(kettle))
    return dict(scene_id=scene_id,home_intervals=schedule,timeline=timeline,
                observed_minute_mains_w=actual_minute,minute_mains_w=minute,removed_wh=removed_wh,
                kettle_observed_w=kettle,kettle_scenario_w=edited,long_cycle_grid_w=long_grid,
                observed_long_meter_w=long_meter,physical_minutes=bool((minute >= 0).all()),
                negative_seconds=int((total < 0).sum()),minimum_minute_w=float(minute.min()),
                available_kettle_seconds=int(np.isfinite(kettle).sum()))
