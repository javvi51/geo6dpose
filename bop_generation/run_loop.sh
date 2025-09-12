#!/bin/bash

N=500  # Set the number of runs

for i in $(seq 1 $N); do
    echo "Run $i/$N"
    blenderproc run gen_data_bop_3dof.py
done