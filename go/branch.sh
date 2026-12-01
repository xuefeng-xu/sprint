#!/bin/bash

for i in {1..3}
do
    for branch in {2..16..1}
    do
        go run search.go -dataset $1 -n0 100 -beamw $2 -branch $branch
    done
done

python plot.py branch --dataset $1 --beamw $2
