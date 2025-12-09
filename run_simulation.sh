#!/usr/bin/env bash
set -euo pipefail

c1_values=(0.00000007 0.00000012 0.00000019 0.00000030 0.00000048 0.00000076 0.00000122 0.00000195 0.00000313 0.00000500 0.00000800)
c2_values=(0.0000002 0.0000006 0.0000017 0.000005 0.000015 0.000045 0.000135)

for c1 in "${c1_values[@]}"; do
    for c2 in "${c2_values[@]}"; do
        python run_simulation.py -d1 oxaliplatin -d2 Pyronaridine -c FaDu -c1 "$c1" -c2 "$c2"
    done
done