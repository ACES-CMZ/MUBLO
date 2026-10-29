"""
Joint tclean of the two array configurations of one band.

Run inside CASA (pipeline build not required):

    BAND=B7 IMTYPE=cont            casa --nogui --nologger -c image_joint.py
    BAND=B7 IMTYPE=line SPW=25     casa --nogui --nologger -c image_joint.py

Environment:
    BAND        B7 or B9
    IMTYPE      cont | line
    SPW         spectral window id, required for IMTYPE=line
    NPROC       number of MPI servers; >1 sets tclean parallel=True
    CONTSUB     if set to 1, line cubes are made from the continuum-subtracted
                *_targets_line.ms instead of *_targets.ms
    DATACOLUMN  override the automatic data/corrected choice

Continuum images cover the full primary-beam field of view; line cubes are
restricted to a 4.6 arcsec box centred on the MUBLO, which is what makes cubes
at the TM1 cell size affordable.

Line cubes default to the *non* continuum-subtracted MS.  The MUBLO line width
is sigma ~ 160 km/s (FWHM ~ 380 km/s, i.e. 0.43 GHz at 337 GHz), comparable to
a spectral window, so the pipeline cont.dat "line-free" ranges are not clearly
free of its wings; keeping the continuum in leaves that decision to the
downstream analysis.  Set CONTSUB=1 to use the pipeline-subtracted MS instead.

Continuum images use the pipeline cont.dat channel selection.  cont.dat records
LSRK frequency ranges, while MS selection works in the MS frame (TOPO), so the
ranges are converted to per-EB channel ranges here via ms.cvelfreqs.
"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402


def selfcal_ok(member_key):
    return config.selfcal_succeeded(member_key)


def lsrk_cont_ranges(member_key, spw):
    """cont.dat continuum ranges for one spw, as (lo_Hz, hi_Hz) pairs in LSRK."""
    payload = config.read_selfcal_json(member_key)
    if payload is None:
        return []
    sel = payload["scal_targets"][0].get("spwsel_lsrk") or {}
    entry = sel.get("spw%d" % spw)
    if not entry:
        return []
    entry = entry.replace(" LSRK", "").strip()
    ranges = []
    for chunk in entry.split(";"):
        lo, hi = chunk.split("~")
        hi = hi.replace("GHz", "")
        ranges.append((float(lo) * 1e9, float(hi) * 1e9))
    return ranges


def lsrk_freqs(vis, spw):
    """LSRK frequency of every channel of one spw of one MS."""
    from casatools import ms as mstool
    myms = mstool()
    myms.open(vis)
    freqs = np.array(myms.cvelfreqs(spwids=[spw], mode="channel", outframe="LSRK"))
    myms.close()
    return freqs


def delivered_lsrk_range(member_key, spw):
    """(lo, hi, dnu) in Hz of the delivered per-configuration cube for one spw.

    The pipeline cubes carry SPECSYS=LSRK axes derived with the pipeline's own
    frame conversion over the whole execution, so they are the authority on
    which LSRK frequencies a configuration actually covers.  ms.cvelfreqs
    evaluates the TOPO->LSRK conversion at a single time and lands ~20 MHz low
    in Band 9, which is enough to leave single-configuration channels at the
    edge of the joint cube.
    """
    import glob
    from astropy.io import fits

    pattern = os.path.join(config.MEMBERS[member_key]["path"], "product",
                           "*_sci.spw%d.cube.I*.pbcor.fits" % spw)
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    header = fits.getheader(files[0])
    f0 = header["CRVAL3"] + (1 - header["CRPIX3"]) * header["CDELT3"]
    f1 = f0 + (header["NAXIS3"] - 1) * header["CDELT3"]
    return min(f0, f1), max(f0, f1), abs(header["CDELT3"])


def common_spectral_axis(band, vislist, spw, binning, margin=2):
    """(start, width, nchan) covering only the frequencies both configurations saw.

    The two array configurations were executed months apart, so their spectral
    windows sit at different LSRK frequencies -- 59.9 MHz apart in Band 9, which
    is 61 native channels.  Over that non-overlapping fraction of the band only
    one configuration contributes, the synthesised beam there is the single-
    configuration beam, and ``restoringbeam='common'`` then degrades the whole
    cube to it.  Restricting the cube to the common range avoids that.

    ``margin`` drops a couple of native channels at each end so that rounding
    against the delivered grids cannot readmit an edge channel.
    """
    lo, hi, dnu = -np.inf, np.inf, None
    for member_key in config.BANDS[band]["members"]:
        delivered = delivered_lsrk_range(member_key, spw)
        if delivered is None:
            lo, hi, dnu = -np.inf, np.inf, None
            break
        lo = max(lo, delivered[0])
        hi = min(hi, delivered[1])
        dnu = delivered[2] if dnu is None else dnu

    if dnu is None:
        print("   no delivered cube for spw %d; falling back to ms.cvelfreqs" % spw)
        lo, hi = -np.inf, np.inf
        for vis in vislist:
            freqs = lsrk_freqs(vis, spw)
            if freqs.size == 0:
                raise IOError("no LSRK frequencies for spw %d of %s" % (spw, vis))
            lo = max(lo, freqs.min())
            hi = min(hi, freqs.max())
            dnu = abs(freqs[1] - freqs[0]) if dnu is None else dnu

    lo += margin * dnu
    hi -= margin * dnu
    width = dnu * binning
    nchan = int(np.floor((hi - lo) / width))
    return lo, width, nchan


def channel_selection(vis, spw, ranges):
    """Translate LSRK frequency ranges into a ``spw:chan~chan`` selection string.

    The MS spectral axis is TOPO, so each channel's LSRK frequency is computed
    with ms.cvelfreqs and matched against the cont.dat ranges.
    """
    if not ranges:
        return str(spw)
    freqs = lsrk_freqs(vis, spw)

    if freqs.size == 0:
        print("   WARNING: no LSRK frequencies returned for spw %d of %s; "
              "using the whole spw" % (spw, os.path.basename(vis)))
        return str(spw)

    keep = np.zeros(freqs.size, dtype=bool)
    for lo, hi in ranges:
        keep |= (freqs >= lo) & (freqs <= hi)
    if not keep.any():
        print("   WARNING: no channels of spw %d fall in the cont.dat ranges for %s; "
              "using the whole spw" % (spw, os.path.basename(vis)))
        return str(spw)

    edges = np.diff(keep.astype(int))
    starts = list(np.where(edges == 1)[0] + 1)
    stops = list(np.where(edges == -1)[0])
    if keep[0]:
        starts.insert(0, 0)
    if keep[-1]:
        stops.append(freqs.size - 1)
    chunks = ";".join("%d~%d" % (a, b) for a, b in zip(starts, stops))
    return "%d:%s" % (spw, chunks)


def uniform_vis(band, vislist, columns):
    """Give every MS the same data column by splitting the odd ones out.

    tclean takes a single ``datacolumn`` for all visibilities, so when one
    configuration has self-calibration and another does not, each MS is split
    with its own preferred column into DATA.
    """
    if len(set(columns)) == 1:
        return list(vislist), columns[0]

    from casatasks import split
    outdir = os.path.join(config.WORKROOT, "vis", band)
    os.makedirs(outdir, exist_ok=True)
    out = []
    for vis, col in zip(vislist, columns):
        dest = os.path.join(outdir, os.path.basename(vis))
        if not os.path.exists(dest):
            print("   splitting %s (%s) -> %s" % (os.path.basename(vis), col, dest))
            split(vis=vis, outputvis=dest, datacolumn=col, keepflags=True,
                  reindex=False)
        out.append(dest)
    return out, "data"


def gather(band, use_contsub):
    """Visibility list, data column and per-vis spw metadata for one band."""
    vislist, columns, members = [], [], []
    for member_key in config.BANDS[band]["members"]:
        ok = selfcal_ok(member_key)
        print("   %-7s selfcal=%s" % (member_key, ok))
        for asdm in config.MEMBERS[member_key]["asdms"]:
            vis = config.target_ms(member_key, asdm, line=use_contsub)
            if not os.path.exists(vis):
                raise IOError("missing %s -- run restore_member.py for %s"
                              % (vis, member_key))
            vislist.append(vis)
            columns.append("corrected" if ok else "data")
            members.append(member_key)
    return vislist, columns, members


def export(imagename, mtmfs):
    """pb-correct and write FITS for the products worth keeping."""
    from casatasks import impbcor, exportfits
    tt = ".tt0" if mtmfs else ""
    img = imagename + ".image" + tt
    pb = imagename + ".pb" + tt
    pbcor = imagename + ".image" + tt + ".pbcor"

    if os.path.exists(img) and os.path.exists(pb):
        if os.path.exists(pbcor):
            shutil.rmtree(pbcor)
        impbcor(imagename=img, pbimage=pb, outfile=pbcor, cutoff=0.1)

    for suffix in (".image" + tt, ".image" + tt + ".pbcor", ".residual" + tt,
                   ".pb" + tt, ".model" + tt, ".mask"):
        casaimage = imagename + suffix
        if os.path.exists(casaimage):
            fitsname = casaimage + ".fits"
            exportfits(imagename=casaimage, fitsimage=fitsname, overwrite=True,
                       dropdeg=True, velocity=False, optical=False)
            print("   wrote %s" % fitsname)


def main():
    band = os.environ.get("BAND")
    imtype = os.environ.get("IMTYPE", "cont")
    if band not in config.BANDS:
        raise ValueError("set BAND to one of %s (got %r)" % (sorted(config.BANDS), band))
    if imtype not in ("cont", "line"):
        raise ValueError("IMTYPE must be cont or line (got %r)" % imtype)

    bandcfg = config.BANDS[band]
    nproc = int(os.environ.get("NPROC", "1"))
    use_contsub = imtype == "line" and os.environ.get("CONTSUB", "0") == "1"

    print("=== joint %s image, band %s" % (imtype, band))
    vislist, columns, vis_members = gather(band, use_contsub)
    vislist, datacolumn = uniform_vis(band, vislist, columns)
    datacolumn = os.environ.get("DATACOLUMN", datacolumn)
    print("   datacolumn = %s" % datacolumn)
    for vis in vislist:
        print("   vis %s" % vis)

    outdir = os.path.join(config.IMAGEDIR, band)
    os.makedirs(outdir, exist_ok=True)

    from casatasks import tclean

    common = dict(
        vis=vislist,
        datacolumn=datacolumn,
        field=config.FIELD,
        phasecenter=config.PHASECENTER,
        cell=bandcfg["cell"],
        gridder="standard",
        weighting="briggs",
        robust=config.ROBUST,
        pblimit=0.1,
        pbcor=False,
        interactive=False,
        parallel=nproc > 1,
        **config.AUTOMASK
    )

    if imtype == "cont":
        spwsel = []
        for vis, member_key in zip(vislist, vis_members):
            per_spw = [channel_selection(vis, spw, lsrk_cont_ranges(member_key, spw))
                       for spw in bandcfg["spws"]]
            spwsel.append(",".join(per_spw))
            print("   %s cont channels: %s"
                  % (os.path.basename(vis), spwsel[-1][:110] + "..."))

        imagename = os.path.join(outdir, "G0.025-0.073_%s_joint_cont" % band)
        tclean(imagename=imagename,
               spw=spwsel,
               specmode="mfs",
               deconvolver="mtmfs",
               nterms=2,
               scales=bandcfg["scales"],
               reffreq=bandcfg["reffreq"],
               imsize=[bandcfg["cont_imsize"]] * 2,
               niter=config.CONT_NITER,
               nsigma=config.CONT_NSIGMA,
               threshold="0mJy",
               cyclefactor=2.0,
               **common)
        export(imagename, mtmfs=True)
    else:
        spw = os.environ.get("SPW")
        if spw is None:
            raise ValueError("IMTYPE=line requires SPW")
        spw = int(spw)
        if spw not in bandcfg["spws"]:
            raise ValueError("spw %d is not in band %s (%s)"
                             % (spw, band, bandcfg["spws"]))

        tag = "spw%d" % spw
        if use_contsub:
            tag += "_contsub"
        imagename = os.path.join(outdir, "G0.025-0.073_%s_joint_%s" % (band, tag))

        start, width, nchan = common_spectral_axis(band, vislist, spw,
                                                   bandcfg["line_width"])
        print("   spw %d common LSRK range: %.5f - %.5f GHz, %d channels of %.4f MHz"
              % (spw, start / 1e9, (start + nchan * width) / 1e9, nchan, width / 1e6))

        tclean(imagename=imagename,
               spw=str(spw),
               specmode="cube",
               outframe="LSRK",
               start="%.6fHz" % start,
               width="%.6fHz" % width,
               nchan=nchan,
               deconvolver="hogbom",
               imsize=[bandcfg["line_imsize"]] * 2,
               restoringbeam="common",
               niter=config.LINE_NITER,
               nsigma=config.LINE_NSIGMA,
               threshold="0mJy",
               cyclefactor=1.5,
               perchanweightdensity=True,
               **common)
        export(imagename, mtmfs=False)

    print("=== done: %s" % imagename)


main()
