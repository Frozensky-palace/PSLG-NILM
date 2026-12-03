"""CPU-only request/decoder audit on the 72 previously linked training requests."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import c1c_realize as lane
import c1_internal_condition_preflight_20261127 as prep
import c1_interval_request_anchor_20261127 as anchor

ROOT = lane._REPO
OUT = ROOT / 'artifacts_local/c1_frozen_interval_interface_20261127'
read = prep.prior.audit.load
save = prep.prior.write_once


def requests_with_fields(requests, packets, source):
    binned, explicit = [], []
    for req in requests:
        packet = packets[source + '-' + req['support_activity_id']]
        ref = anchor.decode(packet)
        mask = np.zeros((2, packet['n']))
        for q in ref:
            if q['kind'] in ('dip', 'bump'):
                mask[int(q['kind'] == 'bump'), q['start']:q['end']] = 1
        left = 0
        bucket_request = deepcopy(req)
        for slot in bucket_request['runs']:
            right = left + slot['length_samples']
            slot['shape_bins16'] = [prep.coverage(m, left, right).tolist() for m in mask]
            left = right
        assert left == req['total_samples'] == packet['n']
        binned.append(bucket_request)
        explicit.append(dict(req, internal_intervals=packet['intervals']))
    return binned, explicit


def run(composer, requests, route, power):
    trace = []
    def capture(layer, inputs):
        joint = inputs[0].detach().cpu().numpy()[0]
        z, condition = np.split(joint, [composer.model.latent_dim])
        trace.append((hashlib.sha256(z.tobytes()).hexdigest(),
                      hashlib.sha256(condition.tobytes()).hexdigest()))
    hook = composer.model.fc_decode.register_forward_pre_hook(capture)
    try:
        batch = lane.Z.realize_arm('PG', route['tag'], route['sample_seconds'],
                                   requests, power, {}, {}, composer, None)
    finally:
        hook.remove()
    assert len(batch['waves']) == len(requests)
    assert len(trace) == sum(len(r['runs']) for r in requests)
    return batch, trace


def measurements(x, left, right, dt):
    y = x[left:right]
    bottom = np.quantile(y, .10)
    # Use the centre of all bottom-decile cells; it stays defined on flat runs.
    centre = (np.flatnonzero(y <= bottom).mean() + left + .5) * dt
    margin = max(1, round(30 / dt))
    flank = np.r_[x[max(0, left-margin):left], x[right:right+margin]]
    return dict(position_s=float(centre), floor_w=float(bottom),
                depth_w=float(np.median(flank)-bottom) if len(flank) else None,
                below10_s=float((y < 10).sum()*dt))


def plot(example):
    real, pred, bin_pred, q, dt, aid = example
    a, b = q['start'], q['end']
    pad = max(2, round(90/dt))
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'], 'axes.unicode_minus':False})
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), layout='constrained')
    for ax, (lo, hi) in zip(axes, [(0,len(real)),(max(0,a-pad),min(len(real),b+pad))]):
        t = (np.arange(lo, hi)+.5)*dt/60
        ax.plot(t, real[lo:hi], color='#25554e', label='真实功率', lw=1.6)
        ax.plot(t, bin_pred[lo:hi], color='#ca753c', label='附时间桶的冻结输出', lw=2.6)
        ax.plot(t, pred[lo:hi], color='#2c4778', label='附显式区间的冻结输出', lw=1.1, ls='--')
        ax.axvspan(a*dt/60, b*dt/60, color='#379f88', alpha=.16, label='人工低谷')
        ax.set_ylabel('功率 / W')
    axes[0].legend(ncol=2, fontsize=9)
    axes[0].set_title(f'{aid} · 分层 CVAE · 种子 42 · 整次活动')
    axes[1].set_title('人工低谷前后各 90 秒')
    axes[1].axhline(10, color='gray', lw=.8, ls=':')
    axes[1].set_xlabel('活动内时间 / 分钟')
    fig.savefig(OUT/'real_and_frozen.png', dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    freeze = read(lane.FREEZE)
    for key in ('adapter','decode_core'):
        assert lane.sha(ROOT/freeze[key]['path']) == freeze[key]['sha256']
    packet_file = anchor.OUT/'requests_explicit.json'
    history = prep.link.out/'paired.json'
    packets, links = read(packet_file), read(history)['links']
    assert len(packets) == 40 and len(links) == 72
    save(OUT/'design.json', dict(script=lane.sha(Path(__file__)), freeze=lane.sha(lane.FREEZE),
         packets=lane.sha(packet_file), links=lane.sha(history), torch=torch.__version__,
         design='All 24 frozen Lane C P-G models, matched 72 requests. Original, supplied 2x16 occupancy per slot and supplied explicit intervals. Same seed rule. Hook the actual fc_decode input. Per-model positive control: multiply donor watts by 0.8 on first request, same seed. Display first REFIT seed42 B request with a reviewed dip; first dip in chronological order. No training.',
         metrics='Only reviewed dip intervals: centre of bottom decile (ties included), signed depth = median available outside flanks of 30 seconds minus within-window p10, cumulative time below 10 W. Whole-cycle absolute energy error on all requests. Descriptive comparison with truth, not performance of an interval-conditioned model.'))
    rows, models, figure = [], {}, None
    for route in freeze['routes'].values():
        sid, arm, tag = route['source'], route['arm'], route['tag']
        lane.bind_route(route)
        all_requests, _ = lane.load_requests(route, None)
        reqs = [r for r in all_requests if r['request_id'] in links]
        binned, explicit = requests_with_fields(reqs, packets, sid)
        with np.load(lane.Z.POOL/tag/f'state_library_{tag}'/'state_waveforms.npz') as npz:
            power = npz['power_w']
        replay = freeze['reuse'][tag]['R']
        assert lane.sha(ROOT/replay['path']) == replay['sha256_file']
        with np.load(ROOT/replay['path']) as npz:
            truth = {r['request_id']: npz[r['request_id']] for r in reqs}
        for iid, m in freeze['models'].items():
            if (m['source'],m['arm']) != (sid,arm):
                continue
            path = ROOT/'artifacts_local/dsr1_c1_lane_c_20261102/out'/iid/'model.pt'
            assert lane.sha(path) == m['model_sha256']
            payload = torch.load(path, map_location='cpu', weights_only=False)
            dt = route['sample_seconds']
            comp = lane.Z.pg_composer(payload, tag, dt)
            width = comp.model.fc_decode.in_features - comp.model.latent_dim
            assert width == payload['condition_dim'] == 4 + route['k_states']
            base, tb = run(comp, reqs, route, power)
            bins, th = run(comp, binned, route, power)
            exact, te = run(comp, explicit, route, power)
            assert tb == th == te
            control, tc = run(comp, reqs[:1], route, power*.8)
            assert [z for z,c in tc] == [z for z,c in tb[:len(tc)]]
            assert any(c != d for (_,c),(_,d) in zip(tc,tb))
            fid = reqs[0]['request_id']
            delta = float(np.max(np.abs(control['waves'][fid]-base['waves'][fid])))
            assert delta > 0
            models[iid] = dict(source=sid, arm=arm, condition_dim=width, latent_dim=comp.model.latent_dim,
                requests=len(reqs), hooked_slots=len(tb), trace_sha256=hashlib.sha256(json.dumps(tb).encode()).hexdigest(),
                model_sha256=m['model_sha256'], positive_max_delta_w=delta)
            for r in reqs:
                rid = r['request_id']
                aid = links[rid]['aid']
                w = exact['waves'][rid]
                assert w.tobytes() == bins['waves'][rid].tobytes() == base['waves'][rid].tobytes()
                real = truth[rid]
                reconstructed = np.concatenate([power[s['donor_offset_start']:s['donor_offset_end']] for s in r['runs']])
                assert np.array_equal(real,reconstructed) and real.shape == w.shape
                dips = sorted((q for q in anchor.decode(packets[aid]) if q['kind']=='dip'), key=lambda q:q['start'])
                obs = []
                for q in dips:
                    values = [measurements(x,q['start'],q['end'],dt) for x in (real,w)]
                    obs.append(dict(key=q['key'], real=values[0], frozen=values[1]))
                rows.append(dict(instance=iid, activity=aid, request=rid, dips=obs,
                                 energy_error_wh=float(abs(w.sum()-real.sum())*dt/3600),
                                 identical_three_ways=True))
                if figure is None and sid=='D3' and arm=='B' and m['seed']==42 and dips:
                    figure = real,w,bins['waves'][rid],dips[0],dt,aid
        print(sid,arm,'verified', flush=True)
    assert len(models)==24 and len(rows)==432
    summary = {}
    for sid in ('D1','D2','D3','D4'):
        for arm in ('A','B'):
            by = defaultdict(lambda:defaultdict(list))
            for r in rows:
                m = models[r['instance']]
                if (m['source'],m['arm']) != (sid,arm):
                    continue
                group = by[r['activity']]
                group['energy_error_wh'].append(r['energy_error_wh'])
                for metric in ('position_s','floor_w','depth_w','below10_s'):
                    errors = [abs(d['real'][metric]-d['frozen'][metric]) for d in r['dips']
                              if d['real'][metric] is not None]
                    if errors:
                        group[metric].append(float(np.mean(errors)))
            summary[sid+'|'+arm]={}
            for metric in ('position_s','floor_w','depth_w','below10_s','energy_error_wh'):
                vals = [np.mean(g[metric]) for g in by.values() if g[metric]]
                summary[sid+'|'+arm][metric] = dict(mae=float(np.mean(vals)), activities=len(vals))
    save(OUT/'audit.json',dict(models=models, requests=rows, summary=summary))
    plot(figure)


if __name__ == '__main__':
    main()
