#!/bin/bash
#SBATCH --job-name=mublo_image
#SBATCH --mail-type=NONE
#SBATCH --mail-user=adamginsburg@ufl.edu
#SBATCH --ntasks=16
#SBATCH --nodes=1
#SBATCH --mem=192gb
#SBATCH --time=96:00:00
#SBATCH --qos=astronomy-dept-b
#SBATCH --account=astronomy-dept
#SBATCH --export=ALL
#
# Joint tclean of both array configurations of one band.
#
#   sbatch --export=ALL,BAND=B7,IMTYPE=cont          run_image.sbatch
#   sbatch --export=ALL,BAND=B7,IMTYPE=line,SPW=25   run_image.sbatch
#
# Optional: CONTSUB=1 to image the pipeline continuum-subtracted MSs.
# Optional line overrides (see image_joint.py): LINE_WIDTH, OUT_TAG, LINE_NSIGMA,
# LINE_NITER, NOISETHRESHOLD, UVTAPER, MULTISCALE.  With OUT_TAG set the JvM
# correction is applied to the tagged cube at the end.

set -euo pipefail

pwd; hostname; date
echo "BAND=${BAND} IMTYPE=${IMTYPE} SPW=${SPW:-} CONTSUB=${CONTSUB:-0}"

SCRIPT_DIR="/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/joint_imaging"
WORKROOT="${SCRIPT_DIR}/work"
LOGDIR="${WORKROOT}/logs"
mkdir -p "${LOGDIR}"

CASA=/blue/adamginsburg/adamginsburg/casa/casa-6.6.6-17-pipeline-2025.1.0.35-py3.10.el8/bin/casa
MPICASA=/blue/adamginsburg/adamginsburg/casa/casa-6.6.6-17-pipeline-2025.1.0.35-py3.10.el8/bin/mpicasa

# one MPI master plus (ntasks-1) tclean servers
export NPROC=$((SLURM_NTASKS - 1))

TAG="${BAND}_${IMTYPE}${SPW:+_spw$SPW}${OUT_TAG:-}"
STAMP=$(date +%Y-%m-%d_%H_%M_%S)
LOGFILE="${LOGDIR}/casa_image_${TAG}_${STAMP}.log"

RUNDIR="${WORKROOT}/tclean/${TAG}"
mkdir -p "${RUNDIR}"
cd "${RUNDIR}"

echo "casa log: ${LOGFILE}"
${MPICASA} -n ${SLURM_NTASKS} ${CASA} --nogui --nologger \
    --logfile "${LOGFILE}" \
    -c "${SCRIPT_DIR}/image_joint.py"

if [ -n "${OUT_TAG:-}" ] && [ "${IMTYPE}" = "line" ]; then
    SUB=""; [ "${CONTSUB:-0}" = "1" ] && SUB="_contsub"
    BASENAME="${WORKROOT}/images/${BAND}/G0.025-0.073_${BAND}_joint_spw${SPW}${SUB}${OUT_TAG}"
    JVM_BASENAMES="${BASENAME}" ${CASA} --nogui --nologger \
        --logfile "${LOGDIR}/casa_jvm_${TAG}_${STAMP}.log" \
        -c "${SCRIPT_DIR}/apply_jvm.py"
fi

date
echo "imaging of ${TAG} finished"
