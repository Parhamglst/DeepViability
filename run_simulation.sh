#!/usr/bin/env bash
set -euo pipefail

c1_values=(3e-10 3e-9 3e-8)
c2_values=(1e-6 1e-5 1e-4)

for c1 in "${c1_values[@]}"; do
    for c2 in "${c2_values[@]}"; do
        if [[ "$c1" == "0.000000" ]]; then
            python run_simulation.py -d1 Docetaxel -c MCF7 -c1 "$c2"
        fi
        if [[ "$c2" == "0.000000" ]]; then
            python run_simulation.py -d1 Fluorouracil -c MCF7 -c1 "$c1"
        fi
        if [[ "$c1" != "0.000000" && "$c2" != "0.000000" ]]; then
            python run_simulation.py -d1 Docetaxel -d2 Fluorouracil -c MCF7 -c1 "$c1" -c2 "$c2"
        fi
    done
done