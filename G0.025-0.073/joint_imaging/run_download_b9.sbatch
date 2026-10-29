#!/bin/bash
#SBATCH --job-name=mublo_b9_raw
#SBATCH --mail-type=NONE
#SBATCH --mail-user=adamginsburg@ufl.edu
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=8gb
#SBATCH --time=48:00:00
#SBATCH --qos=astronomy-dept-b
#SBATCH --account=astronomy-dept
#SBATCH --export=ALL
#
# Fetch the Band 9 raw ASDMs and auxiliary (calibration + script) packages,
# which are the only inputs to restore_member.py that are not yet on disk.
# ~156 GB of tars; they are untarred into the 2025.1.00021.S tree in place.

set -euo pipefail

pwd; hostname; date

SCRIPT_DIR="/orange/adamginsburg/ACES/broadline_sources/G0.025-0.073/joint_imaging"
PYTHON=/blue/adamginsburg/adamginsburg/miniconda3/envs/python313/bin/python

${PYTHON} "${SCRIPT_DIR}/download_b9_raw.py"

date
echo "Band 9 raw download finished"
