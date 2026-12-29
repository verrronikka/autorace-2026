#!/usr/bin/env python3
"""Summarize a blackbox_* directory (samples.csv + events.csv).

Usage:
  python3 analyze_blackbox.py /path/to/blackbox_20261224_...
  python3 analyze_blackbox.py <dir> --plot report.png
"""
import argparse
import csv
import math
import statistics
from pathlib import Path


def fnum(row, key, default=float('nan')):
    v = row.get(key, '')
    if v == '' or v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--plot', default='')
    args = ap.parse_args()
    d = Path(args.run_dir)
    samples = list(csv.DictReader(open(d / 'samples.csv', encoding='utf-8')))
    events = list(csv.DictReader(open(d / 'events.csv', encoding='utf-8')))
    print(f'run: {d}')
    print(f'samples: {len(samples)}, events: {len(events)}')
    if not samples:
        return
    t = [fnum(r, 'mono_s') for r in samples]
    print(f'duration: {t[-1] - t[0]:.1f} s')

    # state transitions
    print('\n--- state transitions ---')
    prev = None
    transitions = []
    for r in samples:
        st = r.get('state', '')
        if st and st != prev:
            transitions.append((fnum(r, 'mono_s'), st))
            print(f'  t={fnum(r, "mono_s"):7.1f}  {st}')
            prev = st

    # key events
    print('\n--- mission events (unique tails) ---')
    for e in events:
        print(f'  t={float(e["mono_s"]):7.2f}  {e["data"]}')

    # lane stats
    ok = [fnum(r, 'lane_ok') for r in samples]
    ok = [x for x in ok if not math.isnan(x)]
    okL = [fnum(r, 'lane_okL') for r in samples]
    okR = [fnum(r, 'lane_okR') for r in samples]
    e = [fnum(r, 'lane_e') for r in samples if not math.isnan(fnum(r, 'lane_e'))]
    psi = [fnum(r, 'lane_psi') for r in samples if not math.isnan(fnum(r, 'lane_psi'))]
    conf = [fnum(r, 'lane_conf') for r in samples if not math.isnan(fnum(r, 'lane_conf'))]
    print('\n--- lane ---')
    if ok:
        print(f'lane ok fraction: {sum(1 for x in ok if x > 0.5) / len(ok):.2f}')
    if okL and okR:
        print(f'okL fraction: {sum(1 for x in okL if x > 0.5) / len(okL):.2f}, '
              f'okR fraction: {sum(1 for x in okR if x > 0.5) / len(okR):.2f}')
    if e:
        print(f'e: mean={statistics.mean(e):+.3f} min={min(e):+.3f} max={max(e):+.3f} '
              f'stdev={statistics.pstdev(e):.3f}')
    if psi:
        print(f'psi: mean={statistics.mean(psi):+.3f} min={min(psi):+.3f} max={max(psi):+.3f} '
              f'stdev={statistics.pstdev(psi):.3f}')
    if conf:
        print(f'conf mean={statistics.mean(conf):.2f} min={min(conf):.2f}')
    # continuous lane loss (ok=0 or both edges unknown)
    loss = 0.0
    max_loss = 0.0
    for i, r in enumerate(samples):
        if i == 0:
            continue
        dt = fnum(r, 'mono_s') - fnum(samples[i - 1], 'mono_s')
        bad = fnum(r, 'lane_ok', 0) < 0.5
        if bad:
            loss += dt
            max_loss = max(max_loss, loss)
        else:
            loss = 0.0
    print(f'longest continuous lane_ok<0.5: {max_loss:.2f} s')

    # drive stats
    cmd_v = [fnum(r, 'cmd_v') for r in samples if not math.isnan(fnum(r, 'cmd_v'))]
    odom_v = [math.hypot(fnum(r, 'odom_vx', 0), fnum(r, 'odom_vy', 0)) for r in samples]
    odom_v = [x for x in odom_v if not math.isnan(x)]
    cmd_w = [fnum(r, 'cmd_w') for r in samples if not math.isnan(fnum(r, 'cmd_w'))]
    w = [fnum(r, 'odom_wz') for r in samples if not math.isnan(fnum(r, 'odom_wz'))]
    print('\n--- drive ---')
    if cmd_v:
        print(f'cmd_v: max={max(cmd_v):.3f} mean={statistics.mean(cmd_v):.3f}')
    if odom_v:
        print(f'odom speed: max={max(odom_v):.3f} mean={statistics.mean(odom_v):.3f}')
    if cmd_w:
        print(f'cmd_w: max={max(abs(x) for x in cmd_w):.3f} mean abs={statistics.mean(abs(x) for x in cmd_w):.3f}')
    if w:
        print(f'odom wz: max={max(abs(x) for x in w):.3f} mean abs={statistics.mean(abs(x) for x in w):.3f}')
    # path length
    path = 0.0
    for i in range(1, len(samples)):
        dx = fnum(samples[i], 'odom_x', 0) - fnum(samples[i - 1], 'odom_x', 0)
        dy = fnum(samples[i], 'odom_y', 0) - fnum(samples[i - 1], 'odom_y', 0)
        path += math.hypot(dx, dy)
    print(f'odom path length: {path:.2f} m')

    # stalled with nonzero command
    stall = 0.0
    max_stall = 0.0
    for i, r in enumerate(samples):
        if i == 0 or fnum(r, 'cmd_v', 0) <= 0.05:
            stall = 0.0
            continue
        dt = fnum(r, 'mono_s') - fnum(samples[i - 1], 'mono_s')
        v = math.hypot(fnum(r, 'odom_vx', 0), fnum(r, 'odom_vy', 0))
        if v < 0.02:
            stall += dt
            max_stall = max(max_stall, stall)
        else:
            stall = 0.0
    print(f'longest cmd_v>0.05 while odom speed<0.02: {max_stall:.2f} s')

    # command tracking
    if len(cmd_v) > 5 and len(odom_v) > 5:
        n = min(len(cmd_v), len(odom_v))
        errs = [abs(odom_v[i] - max(0, cmd_v[i])) for i in range(n)]
        print(f'mean |odom_speed - cmd_v|: {statistics.mean(errs):.3f}')

    # rough steering oscillation: number of sign flips of cmd_w / duration
    flips = 0
    last_sign = 0
    for x in cmd_w:
        s = 1 if x > 0.05 else (-1 if x < -0.05 else 0)
        if s and last_sign and s != last_sign:
            flips += 1
        if s:
            last_sign = s
    print(f'cmd_w sign flips (>0.05): {flips} ({flips / max(1e-9, t[-1] - t[0]):.2f}/s)')

    # status
    modes = sorted(set(r.get('ap_mode', '') for r in samples if r.get('ap_mode', '')))
    fs = sorted(set(r.get('ap_failsafe', '') for r in samples if r.get('ap_failsafe', '')))
    print('\n--- AP ---')
    print('modes seen:', modes, 'failsafe values:', fs)

    if args.plot:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            tt = [fnum(r, 'mono_s') for r in samples]
            fig, ax = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
            ax[0].plot([fnum(r, 'odom_x', 0) for r in samples],
                       [fnum(r, 'odom_y', 0) for r in samples])
            ax[0].set_ylabel('odom y vs x'); ax[0].axis('equal')
            ax[1].plot(tt, [fnum(r, 'cmd_v', 0) for r in samples], label='cmd_v')
            ax[1].plot(tt, [math.hypot(fnum(r, 'odom_vx', 0), fnum(r, 'odom_vy', 0)) for r in samples],
                       label='odom speed')
            ax[1].legend(); ax[1].set_ylabel('m/s')
            ax[2].plot(tt, [fnum(r, 'cmd_w', 0) for r in samples], label='cmd_w')
            ax[2].plot(tt, [fnum(r, 'odom_wz', 0) for r in samples], label='odom wz')
            ax[2].legend(); ax[2].set_ylabel('rad/s')
            ax[3].plot(tt, [fnum(r, 'lane_e', float('nan')) for r in samples], label='e')
            ax[3].plot(tt, [fnum(r, 'lane_psi', float('nan')) for r in samples], label='psi')
            ax[3].legend(); ax[3].set_ylabel('lane error')
            ok_arr = [fnum(r, 'lane_ok', 0) for r in samples]
            L_arr = [fnum(r, 'lane_okL', 0) for r in samples]
            R_arr = [fnum(r, 'lane_okR', 0) for r in samples]
            ax[4].plot(tt, ok_arr, label='ok')
            ax[4].plot(tt, L_arr, label='okL')
            ax[4].plot(tt, R_arr, label='okR')
            ax[4].legend(); ax[4].set_ylabel('lane flags'); ax[4].set_xlabel('mono s')
            for a in ax:
                a.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(args.plot, dpi=120)
            print('saved plot:', args.plot)
        except Exception as exc:
            print('plot skipped:', exc)


if __name__ == '__main__':
    main()
