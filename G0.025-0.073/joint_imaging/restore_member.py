"""
Restore the calibrated, science-target visibilities for one member OUS.

Run inside a pipeline-enabled CASA:

    MEMBER=B7_TM1 casa --pipeline --nogui --nologger -c restore_member.py

This drives the ALMA-delivered ``member.*.scriptForPI.py`` with ``DOCONTSUB=True``,
which runs

    hifa_restoredata  ->  hif_mstransform  ->  hifa_flagtargets
                      ->  hif_uvcontsub    ->  hif_selfcal

and leaves, in ``<member>/calibrated/working/``,

    <asdm>_targets.ms        science targets, continuum + lines
    <asdm>_targets_line.ms   the same, continuum subtracted using cont.dat

each with DATA = pipeline calibration and CORRECTED_DATA = pipeline calibration
plus the delivered self-calibration solutions.  ``hif_selfcal`` runs in restore
mode here: it applies the ``sc_workdir__*`` gain tables shipped in
``calibration/*auxproducts.tgz`` rather than solving again.

The script is idempotent at member granularity: if ``calibrated/working``
already holds the expected ``*_targets.ms``, it reports and exits, because
scriptForPI refuses to run when ``calibrated/`` exists.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402


def main():
    member_key = os.environ.get("MEMBER")
    if member_key not in config.ALL_MEMBERS:
        raise ValueError("set MEMBER to one of %s (got %r)"
                         % (sorted(config.ALL_MEMBERS), member_key))

    member = config.ALL_MEMBERS[member_key]
    memberdir = member["path"]
    print("=== restoring %s (%s)" % (member_key, member["mous"]))
    print("    %s" % memberdir)

    workdir = config.member_working_dir(member_key)
    existing = [config.target_ms(member_key, a) for a in member["asdms"]]
    if all(os.path.exists(p) for p in existing):
        print("    already restored; %s holds:" % workdir)
        for p in existing:
            print("       %s" % os.path.basename(p))
        return

    rawdir = os.path.join(memberdir, "raw")
    for asdm in member["asdms"]:
        sdm = os.path.join(rawdir, asdm + ".asdm.sdm")
        if not os.path.exists(sdm):
            raise IOError("missing raw ASDM %s -- run joint_imaging/download_b9_raw.py"
                          % sdm)

    calibrated = os.path.join(memberdir, "calibrated")
    if os.path.exists(calibrated):
        raise IOError("%s exists but the expected *_targets.ms are absent; "
                      "delete it to re-run scriptForPI" % calibrated)

    scriptdir = config.member_script_dir(member_key)
    pi_scripts = glob.glob(os.path.join(scriptdir, "member.*.scriptForPI.py"))
    if len(pi_scripts) != 1:
        raise IOError("expected exactly one scriptForPI in %s, found %r"
                      % (scriptdir, pi_scripts))

    if config.read_selfcal_json(member_key) is None:
        print("    no selfcal.json found; this member has no delivered "
              "self-calibration and will be restored without it")
    else:
        print("    delivered self-calibration succeeded: %s"
              % config.selfcal_succeeded(member_key))

    os.chdir(scriptdir)
    print("    running %s from %s" % (os.path.basename(pi_scripts[0]), scriptdir))

    # DOCONTSUB is set explicitly even though scriptForPI turns it on by itself
    # whenever self-calibration succeeded -- it is what triggers the
    # mstransform/uvcontsub/selfcal stages that produce the *_targets*.ms.
    global DOCONTSUB
    DOCONTSUB = True
    execfile(os.path.basename(pi_scripts[0]), globals())  # noqa: F821  (CASA builtin)

    print("=== %s restored; %s contains:" % (member_key, workdir))
    for path in sorted(glob.glob(os.path.join(workdir, "*_targets*.ms"))):
        print("       %s" % os.path.basename(path))


main()
