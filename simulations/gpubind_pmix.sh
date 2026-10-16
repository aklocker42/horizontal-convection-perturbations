#!/bin/bash

if [ -z "$OMPI_COMM_WORLD_LOCAL_RANK" ]; then
    echo using SLURM envars
    local=${SLURM_LOCALID}
    rank=${PMIX_RANK}
else
    echo using OMPI envars
    local=${OMPI_COMM_WORLD_LOCAL_RANK}
    rank=${OMPI_COMM_WORLD_RANK}
fi

gpu=$((0+${local}))

echo rank $rank local $local gpu $gpu
ulimit -c 0  # no core dumps: they are multi-GB and fill the home quota
export CUDA_VISIBLE_DEVICES=$gpu
"$@"
