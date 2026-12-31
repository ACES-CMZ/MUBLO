"""
Configuration for joint (multi-configuration) imaging of the MUBLO at G0.025-0.073.

Program 2025.1.00021.S delivered three bands.  Two of them were observed in two
array configurations with an identical spectral setup, so those two are the ones
that can be imaged jointly:

    Band 7  330-345 GHz   TM1 = uid://A001/X3833/X67e2   TM2 = uid://A001/X3833/X67e4
    Band 9  630-652 GHz   TM1 = uid://A001/X3845/Xa2f    TM2 = uid://A001/X3845/Xa31

Band 3 (uid://A001/X3833/X67e8) has a single configuration and is excluded.

Pipeline self-calibration succeeded for all four members that enter the joint
images (it failed for Band 3), and it improved the dynamic range of every
delivered continuum image:

    member   config   DR (no selfcal)   DR (selfcal)
    X67e2    B7 TM1        10.2             11.4
    X67e4    B7 TM2        84.9             91.2
    Xa2f     B9 TM1         9.3             10.0
    Xa31     B9 TM2        46.3             55.9

so the self-calibrated visibilities (CORRECTED_DATA of the restored
``*_targets.ms``) are what the imaging scripts use.  ``restore_member.py``
re-checks ``SC_success`` in each member's ``*selfcal.json`` at run time and falls
back to DATA if self-calibration did not converge for that member.

This module is plain Python with no CASA or astropy imports so that it can be
imported both by the SLURM submission helpers and from inside casa -c.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE = os.path.join(ROOT, "2025.1.00021.S")

# Everything the joint imaging produces lives here.  Kept out of git; see
# joint_imaging/.gitignore.
WORKROOT = os.path.join(ROOT, "joint_imaging", "work")
IMAGEDIR = os.path.join(WORKROOT, "images")
LOGDIR = os.path.join(WORKROOT, "logs")

# CASA build matching the delivery (data reduced with CASA 6.6.6.18 /
# pipeline 2025.1.0.37; this is the closest local pipeline build).
CASA = ("/blue/adamginsburg/adamginsburg/casa/"
        "casa-6.6.6-17-pipeline-2025.1.0.35-py3.10.el8/bin/casa")
MPICASA = ("/blue/adamginsburg/adamginsburg/casa/"
           "casa-6.6.6-17-pipeline-2025.1.0.35-py3.10.el8/bin/mpicasa")

# MUBLO position (ICRS), same value used throughout this analysis directory.
MUBLO_RA_DEG = 266.4905821
MUBLO_DEC_DEG = -28.9529931
# tclean phasecenter string form of the above
PHASECENTER = "ICRS 17:45:57.73970 -28.57.10.7752"

FIELD = "G0.02467-0.0727"


def _member(sg, grp, mem):
    return os.path.join(ARCHIVE,
                        "science_goal.uid___A001_%s" % sg,
                        "group.uid___A001_%s" % grp,
                        "member.uid___A001_%s" % mem)


MEMBERS = {
    "B7_TM1": dict(
        band="B7", config="TM1",
        mous="uid://A001/X3833/X67e2",
        path=_member("X3833_X67e0", "X3833_X67e1", "X3833_X67e2"),
        asdms=["uid___A002_X12f828c_X2d69"],
    ),
    "B7_TM2": dict(
        band="B7", config="TM2",
        mous="uid://A001/X3833/X67e4",
        path=_member("X3833_X67e0", "X3833_X67e1", "X3833_X67e4"),
        asdms=["uid___A002_X13ad65d_X447f", "uid___A002_X13afef5_X5612"],
    ),
    "B9_TM1": dict(
        band="B9", config="TM1",
        mous="uid://A001/X3845/Xa2f",
        path=_member("X3845_Xa2d", "X3845_Xa2e", "X3845_Xa2f"),
        asdms=["uid___A002_X13cdcf8_Xac82", "uid___A002_X13cdcf8_Xb05e"],
    ),
    "B9_TM2": dict(
        band="B9", config="TM2",
        mous="uid://A001/X3845/Xa31",
        path=_member("X3845_Xa2d", "X3845_Xa2e", "X3845_Xa31"),
        asdms=["uid___A002_X13967c1_Xecfb"],
    ),
}

# Band 3 has only one configuration, so it gets no joint image.  Recorded here
# so the exclusion is explicit rather than implied by absence.
SINGLE_CONFIG_MEMBERS = {
    "B3_TM1": dict(
        band="B3", config="TM1",
        mous="uid://A001/X3833/X67e8",
        path=_member("X3833_X67e6", "X3833_X67e7", "X3833_X67e8"),
        asdms=["uid___A002_X12f828c_X3243", "uid___A002_X12f828c_X35d3"],
    ),
}

ALL_MEMBERS = dict(MEMBERS, **SINGLE_CONFIG_MEMBERS)

BANDS = {
    # Delivered synthesised beams: B7 TM1 0.061x0.048", TM2 0.253x0.183".
    # 0.009" cell gives ~5 pixels across the minor axis of the joint beam.
    # The continuum image covers the TM2 field of view (29.6" across, out to
    # roughly the 20% point of the 17.3" FWHM primary beam at 337 GHz).
    "B7": dict(
        members=["B7_TM1", "B7_TM2"],
        spws=[25, 27, 29, 31],
        reffreq="337.0GHz",
        cell="0.009arcsec",
        cont_imsize=3600,          # 32.4"
        line_imsize=512,           # 4.6"
        line_width=2,              # 2 x 0.977 MHz = 1.74 km/s at 337 GHz
        scales=[0, 5, 15],
    ),
    # B9 TM1 0.067x0.046", TM2 0.368x0.258".  Primary beam FWHM 9.1" at
    # 642 GHz; both delivered images span ~15.5", so 16.2" covers the field.
    "B9": dict(
        members=["B9_TM1", "B9_TM2"],
        spws=[45, 47, 49, 51, 53, 55, 57, 59],
        reffreq="641.0GHz",
        cell="0.009arcsec",
        cont_imsize=1800,          # 16.2"
        line_imsize=512,           # 4.6"
        line_width=4,              # 4 x 0.977 MHz = 1.83 km/s at 641 GHz
        scales=[0, 5, 15],
    ),
}

# Cleaning depth.  nsigma stopping is used instead of a fixed threshold so the
# per-channel noise of the cubes sets the depth without hard-coding numbers.
CONT_NSIGMA = 2.0
LINE_NSIGMA = 3.0
CONT_NITER = 100000
LINE_NITER = 50000
ROBUST = 0.5

# auto-multithresh parameters for ALMA 12m long-baseline data
AUTOMASK = dict(
    usemask="auto-multithresh",
    sidelobethreshold=3.0,
    noisethreshold=5.0,
    lownoisethreshold=1.5,
    negativethreshold=0.0,
    minbeamfrac=0.3,
    growiterations=75,
    dogrowprune=True,
    minpercentchange=1.0,
    fastnoise=False,
)


def member_working_dir(key):
    """Directory holding the restored MSs for one member OUS."""
    return os.path.join(ALL_MEMBERS[key]["path"], "calibrated", "working")


def member_calibration_dir(key):
    return os.path.join(ALL_MEMBERS[key]["path"], "calibration")


def member_script_dir(key):
    return os.path.join(ALL_MEMBERS[key]["path"], "script")


def read_selfcal_json(key):
    """Delivered hif_selfcal summary for one member, or None.

    Before ``restore_member.py`` runs, the summary is still inside
    ``calibration/*auxproducts.tgz``; afterwards scriptForPI has unpacked it
    alongside.  Both locations are searched so the self-calibration decision can
    be inspected at any point.
    """
    import glob
    import json
    import tarfile

    caldir = member_calibration_dir(key)
    loose = glob.glob(os.path.join(caldir, "*selfcal.json"))
    if loose:
        with open(loose[0]) as fh:
            return json.load(fh)

    for tgz in glob.glob(os.path.join(caldir, "*auxproducts.tgz")):
        with tarfile.open(tgz) as tar:
            names = [n for n in tar.getnames() if n.endswith("selfcal.json")]
            if names:
                return json.load(tar.extractfile(names[0]))
    return None


def selfcal_succeeded(key):
    """True when the delivered self-calibration converged for this member."""
    payload = read_selfcal_json(key)
    if payload is None:
        return False
    return any(t.get("sc_success") for t in payload["scal_targets"])


def target_ms(key, asdm, line=False):
    """Restored, science-target-only MS produced by hif_mstransform/hif_uvcontsub.

    ``line=True`` selects the continuum-subtracted MS (``*_targets_line.ms``).
    """
    suffix = "_targets_line.ms" if line else "_targets.ms"
    return os.path.join(member_working_dir(key), asdm + suffix)
