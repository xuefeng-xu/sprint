#!/bin/bash

branch=4

if [ "$1" = "yahoomusic" ]
then
    batchsize=50
    batchstart=10
    batchbeamw=300
    batchstep=20
else
    batchsize=10
    batchstart=2
    batchbeamw=30
    batchstep=2
fi

for i in {1..3}
do
    for ((beamw = 2; beamw <= 30; beamw += 2))
    do
        for pack in 0 1
        do
            go run search.go -dataset "$1" -beamw "$beamw" -pack "$pack" -branch "$branch"
        done
    done
done

python plot.py pack --dataset "$1" --branch "$branch"

for i in {1..3}
do
    for ((beamw = batchstart; beamw <= batchbeamw; beamw += batchstep))
    do
        go run batch/main.go -dataset "$1" -batchsize "$batchsize" -beamw "$beamw" -branch "$branch"
    done
done

python plot.py batch --dataset "$1" --branch "$branch" --batchsize "$batchsize"
