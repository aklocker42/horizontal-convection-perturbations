#!/bin/bash

#SBATCH --job-name=HC_ref_followup
#SBATCH --partition=accel --account=nn11009k --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task=72
#SBATCH --mem-per-gpu=100G
#SBATCH --time=5-00:00:00
#SBATCH --output=/cluster/home/aklocker/HC_reference_followup_%j.out

module purge
module load CrayEnv
module load PrgEnv-cray
module load cudatoolkit craype-accel-nvidia90
module load cray-hdf5-parallel

JUHPC_SETUP_INSTALLDIR=/cluster/projects/nn9874k/aklocker/juhpc_setup
. $JUHPC_SETUP_INSTALLDIR/activate

export UCX_IB_GPU_DIRECT_RDMA=1
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_GPU_IPC_ENABLED=1

export JULIA_NVTX_CALLBACKS=gc

srun /cluster/home/aklocker/gpubind_pmix.sh julia --project=/cluster/projects/nn9874k/aklocker/NumericalEarth-dev /cluster/home/aklocker/run_HC_reference/HC_reference_followup.jl
