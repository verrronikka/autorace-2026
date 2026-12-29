#!/usr/bin/env python3
"""Разбор времени старта/остановки/круга по blackbox (samples.csv + events.csv).

Пример:
  python3 analyze_run_timing.py ~/autorace_runs/blackbox_20261226_...
  python3 analyze_run_timing.py /mnt/u/autorace-prep/run_1611
  python3 analyze_run_timing.py PATH --green-limit 15 --lap-limit 240
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys


def ffloat(v):
    if v is None:
        return None
    v = str(v).strip()
    if not v or v.lower() in ('nan', 'none', '-'):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def find_file(path, name):
    if os.path.isfile(path) and os.path.basename(path) == name:
        return path
    if os.path.isdir(path):
        direct = os.path.join(path, name)
        if os.path.isfile(direct):
            return direct
        hits = []
        for pat in (name, os.path.join('*', name), os.path.join('*', '*', name)):
            hits += glob.glob(os.path.join(path, pat))
        hits = [h for h in hits if os.path.isfile(h)]
        if hits:
            hits.sort(key=lambda p: (p.count(os.sep), p))
            return hits[0]
    return None


def read_events(path):
    """[(wall_s, text)] from events.csv or events.txt."""
    out = []
    if not path:
        return out
    if path.lower().endswith('.csv'):
        with open(path, newline='', errors='ignore') as f:
            for row in csv.DictReader(f):
                t = ffloat(row.get('wall_s'))
                data = row.get('data') or row.get('text') or ''
                if t is not None:
                    out.append((t, data.strip()))
    else:
        for line in open(path, errors='ignore'):
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                t = ffloat(parts[0])
                if t is not None:
                    out.append((t, parts[1].strip()))
    out.sort(key=lambda x: x[0])
    return out


def read_samples(path):
    rows = []
    if not path:
        return rows
    with open(path, newline='', errors='ignore') as f:
        for r in csv.DictReader(f):
            w = ffloat(r.get('wall_s'))
            if w is None:
                continue
            rows.append({
                'wall': w,
                'state': (r.get('state') or '').strip(),
                'event': (r.get('event_last') or '').strip(),
                'vx': ffloat(r.get('odom_vx')),
                'x': ffloat(r.get('odom_x')),
                'y': ffloat(r.get('odom_y')),
                'yaw': ffloat(r.get('odom_yaw')),
                's': ffloat(r.get('s')),
                'light': (r.get('light') or '').strip(),
            })
    rows.sort(key=lambda x: x['wall'])
    return rows


def state_intervals(rows):
    """[(state, t_first, t_last)] consecutive state runs from samples."""
    runs = []
    for r in rows:
        st = r['state'] or None
        if st is None:
            continue
        if runs and runs[-1][0] == st:
            runs[-1][2] = r['wall']
        else:
            runs.append([st, r['wall'], r['wall']])
    return runs


def first_transition(events, dst):
    for t, text in events:
        m = re.search(r'\b([A-Z_]+)\s*->\s*([A-Z_]+)\b', text)
        if m and m.group(2) == dst:
            return t, m.group(1)
    return None, None


def event_value(events, pattern):
    for t, text in events:
        m = re.search(pattern, text)
        if m:
            return t, m
    return None, None


def fmt(v, nd=2):
    return '—' if v is None else f'{v:.{nd}f}'


def analyze(path, args):
    samples_path = find_file(path, 'samples.csv')
    events_path = find_file(path, 'events.csv') or find_file(path, 'events.txt')
    rows = read_samples(samples_path)
    events = read_events(events_path)
    if not rows and not events:
        print(f'Нет samples.csv/events в {path}', file=sys.stderr)
        return 2

    runs = state_intervals(rows)
    # state first/last times from samples; fallback to events
    first, last = {}, {}
    for st, t0, t1 in runs:
        first.setdefault(st, t0)
        last[st] = t1
    if events:
        for dst in ('ACCEL', 'BRAKE_HOLD', 'LANE', 'FINISH', 'DONE', 'HELD', 'BAR_APPROACH'):
            if dst not in first:
                t, _ = first_transition(events, dst)
                if t is not None:
                    first[dst] = t
        if 'ACCEL' not in first:
            t, _ = first_transition(events, 'BRAKE_HOLD')
            if t is not None:
                first['ACCEL'] = t
    if 'ACCEL' not in first and rows:
        first['ACCEL'] = rows[0]['wall']
    if 'ACCEL' not in first:
        print(f'Не найден старт (ACCEL) в {path}', file=sys.stderr)
        return 2

    t_start = first['ACCEL']
    # When the traffic light is respected (run.json respect_light=true), the
    # start/stop time is measured from the green light, not from ACCEL.
    respect_light = None
    run_json = find_file(path, 'run.json')
    if run_json:
        try:
            respect_light = bool(json.loads(open(run_json, encoding='utf-8').read()).get('respect_light'))
        except Exception:
            respect_light = None
    t_green = None
    t_wait = first.get('WAIT_GREEN', t_start - 15.0)
    for r in rows:
        if r['wall'] < t_wait:
            continue
        if r['wall'] > t_start + 3.0:
            break
        ls = r.get('light') or ''
        if not ls:
            continue
        try:
            st = float(ls.split(';')[0])
        except Exception:
            continue
        if st >= 2.5:
            t_green = r['wall']
            break
    if respect_light is None:
        respect_light = bool(t_green is not None
                             and t_green < t_start and t_start - t_green < 3.0)
    t_origin = t_green if (respect_light and t_green is not None) else t_start
    t_trig = first.get('BRAKE_HOLD')
    # event log of patch 3 (exact trigger/stop place)
    ev_trig_t, ev_trig = event_value(events, r'BRAKE: stop trigger at s=([-0-9.]+)')
    ev_stop_t, ev_stop = event_value(
        events, r'BRAKE: stopped at odom_s=([-0-9.]+) m \(trigger s=([-0-9.]+), '
                r'moved ([-+0-9.]+) m')
    # end of the BRAKE_HOLD state (first sample in another state after trigger)
    t_brake_end = None
    if t_trig is not None:
        for r in rows:
            if r['wall'] >= t_trig and r['state'] not in ('', 'BRAKE_HOLD'):
                t_brake_end = r['wall']
                break
    # stop by odometry speed INSIDE BRAKE_HOLD: 2 consecutive samples <= stop_v
    t_stop = None
    stopped_row = None
    if t_trig is not None:
        n = 0
        for r in rows:
            if r['wall'] < t_trig:
                continue
            if t_brake_end is not None and r['wall'] > t_brake_end:
                break
            if r['state'] not in ('BRAKE_HOLD', ''):
                continue
            vx = r['vx']
            if vx is not None and abs(vx) <= args.stop_v:
                n += 1
                if n >= 2:
                    t_stop = r['wall']
                    stopped_row = r
                    break
            else:
                n = 0
    if ev_stop_t is not None:
        t_stop = ev_stop_t
    t_leave = t_brake_end
    if t_leave is None and t_trig is not None:
        for r in rows:
            if r['wall'] >= t_trig and r['state'] in ('LANE', 'DONE'):
                t_leave = r['wall']
                break
        if t_leave is None and 'LANE' in first and first['LANE'] >= t_trig:
            t_leave = first['LANE']
    # trigger/stop position moved along the start heading
    moved_stop = None
    moved_leave = None
    trig_row = None
    if t_trig is not None:
        for r in rows:
            if r['wall'] >= t_trig:
                trig_row = r
                break
    if ev_stop is not None:
        moved_stop = ffloat(ev_stop.group(3))
    if trig_row is not None and trig_row['x'] is not None:
        yaw = trig_row['yaw'] or 0.0

        def moved_to(r):
            if r is None or r['x'] is None:
                return None
            dx = r['x'] - trig_row['x']
            dy = (r['y'] - trig_row['y']) if (r['y'] is not None and trig_row['y'] is not None) else 0.0
            return dx * math.cos(yaw) + dy * math.sin(yaw)

        if moved_stop is None and stopped_row is not None:
            moved_stop = moved_to(stopped_row)
        leave_row = None
        if t_leave is not None:
            for r in rows:
                if r['wall'] >= t_leave:
                    leave_row = r
                    break
        moved_leave = moved_to(leave_row)

    t_hold_end = t_leave
    hold_after_stop = None
    if t_stop is not None and t_hold_end is not None:
        hold_after_stop = t_hold_end - t_stop

    t_finish = first.get('FINISH')
    t_done = first.get('DONE')
    # A level-0 test also ends in DONE after BRAKE_HOLD (no FINISH)
    lap_time = (t_done - t_origin) if t_done is not None else None
    green_to_trigger = (t_trig - t_origin) if t_trig is not None else None
    green_to_stop = (t_stop - t_origin) if (t_stop is not None) else None
    green_to_done = (t_done - t_origin) if t_done is not None else None
    green_ref = green_to_stop if green_to_stop is not None else green_to_trigger

    print(f'== {os.path.abspath(path)}')
    if samples_path:
        print(f'   samples: {samples_path}')
    if events_path:
        print(f'   events : {events_path}')
    print(f'   старт ACCEL            : {fmt(t_start, 2)}')
    if t_green is not None and respect_light:
        print(f'   зелёный свет           : {fmt(t_green, 2)}  (до ACCEL {fmt(t_start - t_green)} с; '
              f'отсчёт времени от зелёного)')
    elif respect_light:
        print('   зелёный свет           : не найден в samples (отсчёт от ACCEL)')
    print(f'   вход BRAKE_HOLD        : {fmt(t_trig, 2)}  (от старта {fmt(green_to_trigger)} с)')
    if ev_trig_t is not None:
        print(f'   patch3 trigger (event) : s={ev_trig.group(1)} m')
    if t_stop is not None:
        print(f'   реальная остановка     : {fmt(t_stop, 2)}  (от старта {fmt(green_to_stop)} с)')
    else:
        print('   реальная остановка     : НЕ обнаружена (скорость не упала до '
              f'{args.stop_v:.3f} м/с)')
    if ev_stop is not None:
        print(f'   patch3 stop (event)    : odom_s={ev_stop.group(1)} m, '
              f'смещение {float(ev_stop.group(3)):+.2f} м')
    print(f'   выход из BRAKE_HOLD    : {fmt(t_hold_end, 2)}  '
          f'(пауза после остановки {fmt(hold_after_stop)} с)')
    print(f'   сдвиг за BRAKE_HOLD    : до остановки {fmt(moved_stop, 2)} м, '
          f'до выхода {fmt(moved_leave, 2)} м')
    states = ' -> '.join(f'{st}@{t0:.2f}' for st, t0, _ in runs)
    print(f'   состояния              : {states}')
    if t_finish is not None:
        print(f'   FINISH                 : {fmt(t_finish, 2)}  (от старта {fmt(t_finish - t_start)} с)')
    if t_done is not None:
        print(f'   DONE                   : {fmt(t_done, 2)}  (отсчёт {fmt(green_to_done)} с до DONE)')
    # events of interest
    interesting = [e for e in events if re.search(
        r'BRAKE:|STALL|HELD|LANE_LOST|LANE_SEARCH|OBSTACLE_AHEAD|DETOUR:|BARRIER:|FINISH:|DONE:', e[1])]
    if interesting:
        print('   ключевые события:')
        for t, text in interesting[:25]:
            print(f'     {t:.2f}  {text[:150]}')
        if len(interesting) > 25:
            print(f'     ... ещё {len(interesting) - 25}')

    ok = True
    accel_seen = (any(r['state'] == 'ACCEL' for r in rows)
                  or any(re.search(r'\b[A-Z_]+\s*->\s*ACCEL\b', text) for _, text in events))
    zone_test = (green_to_trigger is not None and green_to_trigger < 1.0) or not accel_seen
    e2_reason = None
    if not zone_test:
        if t_trig is None:
            e2_reason = 'нет входа в BRAKE_HOLD'
        elif t_stop is None:
            e2_reason = 'остановка не подтверждена'
        elif t_leave is None:
            e2_reason = 'нет выхода из BRAKE_HOLD'
    if green_ref is not None:
        if zone_test:
            print(f'   ЗЕЛЁНАЯ/СТАРТ <= {args.green_limit:g} с : '
                  f'SKIP (тест участка/у стопа; до trigger {fmt(green_to_trigger)} с)')
        else:
            res = green_ref <= args.green_limit
            ok &= res
            print(f'   ЗЕЛЁНАЯ/СТАРТ <= {args.green_limit:g} с : '
                  f'{"PASS" if res else "FAIL"} (получено {green_ref:.2f} с)')
    if e2_reason is not None:
        ok = False
        print(f'   E2 СТОП НА ЖЁЛТОМ       : FAIL ({e2_reason})')
    elif zone_test and t_trig is None:
        print('   E2 СТОП НА ЖЁЛТОМ       : SKIP (тест участка без полного старта)')
    if lap_time is not None and t_finish is not None:
        res = lap_time <= args.lap_limit
        ok &= res
        print(f'   КРУГ <= {args.lap_limit:g} с        : '
              f'{"PASS" if res else "FAIL"} (получено {lap_time:.2f} с)')
    if ev_stop is not None:
        mv = ffloat(ev_stop.group(3))
        if mv is not None and args.stop_move_limit and args.stop_move_limit > 0:
            res = abs(mv) <= args.stop_move_limit
            ok &= res
            print(f'   СДВИГ ПОСЛЕ TRIGGER <= {args.stop_move_limit:g} м : '
                  f'{"PASS" if res else "FAIL"} ({mv:+.2f} м)')
        elif mv is not None:
            print(f'   СДВИГ ПОСЛЕ TRIGGER   : {mv:+.2f} м (инфо; смотрим odom_s остановки)')
        print(f'   ОСТАНОВКА odom_s       : {ev_stop.group(1)} м (клетка/цель ~2.80 м)')
    if t_stop is None and t_trig is not None and t_leave is not None:
        ok = False
        print('   СТОП НА ЖЁЛТОМ         : FAIL (до выхода из BRAKE_HOLD скорость не стала ~0)')
    print(f'   ИТОГ                   : {"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path', help='каталог прогона с samples.csv/events.csv (или файл)')
    ap.add_argument('--stop-v', type=float, default=0.03,
                    help='порог скорости одометрии для "остановился", м/с')
    ap.add_argument('--green-limit', type=float, default=12.0)
    ap.add_argument('--lap-limit', type=float, default=240.0)
    ap.add_argument('--stop-move-limit', type=float, default=0.0,
                    help='порог сдвига после trigger, м; 0 = только информационно '
                         '(критерий остановки — позиция odom_s в клетке)')
    args = ap.parse_args()
    sys.exit(analyze(args.path, args))


if __name__ == '__main__':
    main()
