"""Reconstruct onset windows, actuator residuals and paired date contributions."""
import numpy as np
from report import controls, modes, read
from itertools import groupby

for world in ('v11', 'past148'):
    daily = {}
    for control in controls:
        for mode in modes:
            days, trace = read(world, control, mode)
            flow, nh, do, cmd = trace[:, :, :4].transpose(2, 0, 1)
            over = nh > 4
            daily[control, mode] = 15 * over.reshape(90, 5, 95).sum(2).mean(1)
            if control != 'full5_M':
                continue
            events = []
            for member, row in enumerate(over):
                start = 0
                for active, run in groupby(row):
                    length = sum(1 for _ in run)
                    if active and 4 <= start <= 90:
                        events.append((member, start, length))
                    start += length
            i, t, duration = np.array(events).T
            med = np.median(flow[i[:, None], t[:, None] + np.arange(-2, 4)], axis=0)
            print(world, mode, 'events, median duration, flows, cmd', len(t),
                  np.median(duration), np.round(med).astype(int), np.median(cmd[i,t]))
            if mode in ('rate','track'):
                print('cut/raised percent',100*(flow < cmd-1e-6).mean(),100*(flow > cmd+1e-6).mean())
    for mode in ('floor','bounded','track'):
        d = daily['full5_M',mode]-daily['full5',mode]
        s = daily['full5',mode]-daily['linked_A',mode]
        print(world, mode,'target delta / up / down / shield delta',d.mean(),(d>0).sum(),(d<0).sum(),s.mean())
    for c in controls:
        d = daily[c,'track']-daily[c,'bounded']
        print(world,c,'track sum and July 16',d.sum(),d[np.char.endswith(days.astype(str),'07-16')])
