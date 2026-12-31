#!/bin/bash
#SBATCH --job-name=mublo_restore
#SBATCH --mail-type=NONE
#SBATCH --mail-user=adamginsburg@ufl.edu
#SBATCH --ntasks=8
#SBATCH --nodes=1
#SBATCH --mem=128gb
#SBATCH --time=96:00:00
#SBATCH --qos=astronomy-dept-b
#SBATCH --account=astronomy-dept
#SBATCH --export=ALL
#
# Restore the calibrated science-target visibilities for one member OUS.
#
#   sbatch --export=ALL,MEMBER=B7_TM1 run_restore.sbatch
#
# MEMBER is one of B3_TM1 B7_TM1 B7_TM2 B9_TM1 B9_TM2 (see joint_imaging/config.py).

set -euo pipefail

pwd; hostname; date
echo "MEMBER=${MEMBER}"

SCRIPT_DIR="/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/joint_imaging"
WORKROOT="${SCRIPT_DIR}/work"
LOGDIR="${WORKROOT}/logs"
mkdir -p "${LOGDIR}"

CASA=/blue/adamginsburg/adamginsburg/casa/casa-6.6.6-17-pipeline-2025.1.0.35-py3.10.el8/bin/casa
MPICASA=/blue/adamginsburg/adamginsburg/casa/casa-6.6.6-17-pipeline-2025.1.0.35-py3.10.el8/bin/mpicasa

STAMP=$(date +%Y-%m-%d_%H_%M_%S)
LOGFILE="${LOGDIR}/casa_restore_${MEMBER}_${STAMP}.log"

# scriptForPI chdirs into the member tree; run it from a scratch cwd so that
# stray pipeline files do not land in the repository.
RUNDIR="${WORKROOT}/restore/${MEMBER}"
mkdir -p "${RUNDIR}"
cd "${RUNDIR}"

echo "casa log: ${LOGFILE}"
${MPICASA} -n ${SLURM_NTASKS} ${CASA} --pipeline --nogui --nologger \
    --logfile "${LOGFILE}" \
    -c "${SCRIPT_DIR}/restore_member.py"

date
echo "restore of ${MEMBER} finished"
