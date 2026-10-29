#!/bin/bash
#
# Submit the whole joint-imaging chain with SLURM dependencies:
#
#   download B9 raw  ->  restore each member OUS  ->  joint tclean per band
#                                                     (1 continuum + 1 cube/spw)
#
# Stages that are already complete are skipped, so this is safe to re-run.
#
#   ./submit_all.sh            submit
#   ./submit_all.sh --dry-run  print the sbatch commands only
#
# Job counts: 1 download + 4 restores + 2 continuum + 12 cubes = 19 jobs.

set -euo pipefail

DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${HERE}")"
ARCHIVE="${ROOT}/2025.1.00021.S"

B9_GROUP="${ARCHIVE}/science_goal.uid___A001_X3845_Xa2d/group.uid___A001_X3845_Xa2e"

declare -A MEMBER_DIR=(
  [B7_TM1]="${ARCHIVE}/science_goal.uid___A001_X3833_X67e0/group.uid___A001_X3833_X67e1/member.uid___A001_X3833_X67e2"
  [B7_TM2]="${ARCHIVE}/science_goal.uid___A001_X3833_X67e0/group.uid___A001_X3833_X67e1/member.uid___A001_X3833_X67e4"
  [B9_TM1]="${B9_GROUP}/member.uid___A001_X3845_Xa2f"
  [B9_TM2]="${B9_GROUP}/member.uid___A001_X3845_Xa31"
)
declare -A BAND_MEMBERS=(
  [B7]="B7_TM1 B7_TM2"
  [B9]="B9_TM1 B9_TM2"
)
declare -A BAND_SPWS=(
  [B7]="25 27 29 31"
  [B9]="45 47 49 51 53 55 57 59"
)

submit () {   # submit <dependency-or-empty> <args...>
  local dep="$1"; shift
  local depflag=""
  [[ -n "${dep}" ]] && depflag="--dependency=afterok:${dep}"
  if [[ ${DRY} -eq 1 ]]; then
    echo "sbatch ${depflag} $*" >&2
    echo "DRYJOB"
  else
    sbatch --parsable ${depflag} "$@"
  fi
}

# ---------------------------------------------------------------- download B9
DOWNLOAD_JOB=""
b9_raw_present=1
for m in B9_TM1 B9_TM2; do
  if ! compgen -G "${MEMBER_DIR[$m]}/raw/*.asdm.sdm" > /dev/null; then
    b9_raw_present=0
  fi
done
if [[ ${b9_raw_present} -eq 0 ]]; then
  DOWNLOAD_JOB=$(submit "" "${HERE}/run_download_b9.sbatch")
  echo "download B9 raw            -> job ${DOWNLOAD_JOB}"
else
  echo "download B9 raw            -> already on disk, skipped"
fi

# ------------------------------------------------------------------- restores
declare -A RESTORE_JOB
for member in B7_TM1 B7_TM2 B9_TM1 B9_TM2; do
  workdir="${MEMBER_DIR[$member]}/calibrated/working"
  if compgen -G "${workdir}/*_targets.ms" > /dev/null; then
    echo "restore ${member}            -> already restored, skipped"
    RESTORE_JOB[$member]=""
    continue
  fi
  dep=""
  [[ "${member}" == B9_* ]] && dep="${DOWNLOAD_JOB}"
  jid=$(submit "${dep}" --export=ALL,MEMBER="${member}" \
        --job-name="rst_${member}" "${HERE}/run_restore.sbatch")
  RESTORE_JOB[$member]="${jid}"
  echo "restore ${member}            -> job ${jid}${dep:+ (after ${dep})}"
done

# -------------------------------------------------------------------- imaging
for band in B7 B9; do
  deps=""
  for member in ${BAND_MEMBERS[$band]}; do
    jid="${RESTORE_JOB[$member]}"
    [[ -n "${jid}" ]] && deps="${deps}${deps:+:}${jid}"
  done

  jid=$(submit "${deps}" --export=ALL,BAND="${band}",IMTYPE=cont \
        --job-name="img_${band}_cont" "${HERE}/run_image.sbatch")
  echo "image ${band} continuum      -> job ${jid}${deps:+ (after ${deps})}"

  for spw in ${BAND_SPWS[$band]}; do
    jid=$(submit "${deps}" --export=ALL,BAND="${band}",IMTYPE=line,SPW="${spw}" \
          --job-name="img_${band}_spw${spw}" "${HERE}/run_image.sbatch")
    echo "image ${band} cube spw${spw}     -> job ${jid}${deps:+ (after ${deps})}"
  done
done

echo
echo "squeue -u \$USER -o '%.10i %.18j %.8T %.10M %R'"
