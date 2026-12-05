"""Regressions found by the PyPI 2.0.1 validation (2026-12-04), one test per finding.

Oracles:
- F2  scan: a stat run after isafe equals the same stat run on its own.
- F5  scan r_bins: the parsed edges re-create polars' own labels for the original breaks.
- F7  scan mask: an independent count of the accessible fraction (every window is below
      the cutoff), so no table and a warning that says why.
- F6  discoal_path: a copy of the bundled binary in the working directory runs; a
      missing path raises instead of silently using the bundled binary.
- F10 simulator: values discoal cannot run are rejected before any draw; a failing
      discoal call raises with its exit code and leaves no file.
- F11 rank: a chr-prefixed BED ranks exactly as the numeric BED; no shared chromosome
      raises; no polars-bio coordinate warning (F13).
- F18/F19 polarize/split-maf: unknown method, missing outgroup and missing contig raise.
- adversarial check 2026-12-05: predictions with numeric chromosomes rank as chr-prefixed
      ones; a feature BED with other columns is a ValueError; the saf/eaf rule applies
      only when incomplete soft sweeps are drawn; polars and OS errors end in one
      "Error: ..." line (bugs keep their traceback); --bins 1 is a usage error; a CNN
      trained into a DANN folder leaves the DANN layout (features_da.json) alone.
- polarize --seed and the polarize/split-maf error lines (user decisions 2026-12-05):
      the CLI passes its seed; --seed 1 equals the default; CLI equals API at the same
      seed; failures end in one "Error: ..." line, no "Aborted!".
"""

import gzip
import os
import shutil
import warnings

import numpy as np
import polars as pl
import pytest

import flexsweep as fs
from flexsweep.scan import _parse_breaks_from_rbins, scan, snps_to_r_bins
from tests.test_cli_smoke import _ms_to_vcf

MS = os.path.join(os.path.dirname(__file__), "neutral", "neutral_1.ms.gz")


@pytest.fixture(scope="module")
def vcf_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("vcf")
    _ms_to_vcf(MS, str(d / "sim_chr22.vcf.gz"))
    return d


# --- F2 -------------------------------------------------------------------------------
def test_window_stat_after_isafe_matches_alone(vcf_dir, tmp_path):
    alone = scan(str(vcf_dir), str(tmp_path / "alone"), ["pi"], nthreads=1)["pi"]
    after = scan(str(vcf_dir), str(tmp_path / "after"), ["isafe", "pi"], nthreads=1)
    assert after["isafe"].height > 0
    assert after["pi"].equals(alone)


# --- F5 -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "breaks", [[0.5, 1.0, 2.0], [0.37, 0.55, 0.71, 0.87, 1.05, 1.26, 1.53, 1.88, 2.46, 6.10]]
)
def test_rbins_edges_survive_the_open_top_bin(breaks):
    # rates above the last break fall in polars' "(x, inf]" bin, which broke the parser
    cm = pl.Series("cm_mb", [0.1, 0.4, 0.6, 0.9, 1.2, 1.7, 2.2, 3.0, 7.5, 12.0])
    win = pl.DataFrame(
        {
            "chr": ["chr22"] * cm.len(),
            "start": np.arange(cm.len()) * 100_000 + 1,
            "end": np.arange(cm.len()) * 100_000 + 100_000,
            "cm_mb": cm,
        }
    ).with_columns(pl.col("cm_mb").cut(breaks=breaks).alias("r_bins"))
    assert win["r_bins"].cast(pl.Utf8).str.ends_with("inf]").any()
    edges = _parse_breaks_from_rbins(win)
    assert edges == sorted(edges)
    relabel = cm.cut(breaks=edges).cast(pl.Utf8)
    assert relabel.equals(win["r_bins"].cast(pl.Utf8), check_names=False)

    snps = pl.DataFrame({"chr": ["chr22"] * 3, "positions": [50_000, 750_000, 950_000]})
    out = snps_to_r_bins(snps, win)  # nearest window centres: 0, 7 and 9
    expect = win["r_bins"].cast(pl.Utf8).to_list()
    assert out["r_bins"].cast(pl.Utf8).to_list() == [expect[0], expect[7], expect[9]]


def test_rbins_only_top_bin():
    win = pl.DataFrame({"r_bins": ["(6.1, inf]"]})
    edges = _parse_breaks_from_rbins(win)
    assert edges == [6.1]
    assert pl.Series([7.5, 12.0]).cut(breaks=edges).cast(pl.Utf8).to_list() == ["(6.1, inf]"] * 2


# --- F7 -------------------------------------------------------------------------------
def test_mask_dropping_every_window_says_so(vcf_dir, tmp_path):
    bed = tmp_path / "mask.bed"
    # 30 kb of every 100 kb masked: every 100 kb window is 70% accessible, below 0.95
    with open(bed, "w") as fh:
        for s in range(0, 1_200_000, 100_000):
            fh.write(f"chr22\t{s}\t{s + 30_000}\n")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = scan(
            str(vcf_dir), str(tmp_path / "m"), ["pi"], nthreads=1,
            w_size_bp=100_000, step_bp=10_000,
            accessibility_mask=str(bed), min_accessible=0.95,
        )
    msgs = [str(w.message) for w in rec]
    assert "pi" not in res
    assert not os.path.exists(tmp_path / "m.pi.txt")
    assert any("below 95% accessible" in m for m in msgs), msgs
    assert any("not written" in m for m in msgs), msgs
    assert not any("no full window" in m for m in msgs), msgs


# --- F6 -------------------------------------------------------------------------------
def test_relative_discoal_path_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(fs.DISCOAL, tmp_path / "discoal_copy")
    os.chmod(tmp_path / "discoal_copy", 0o755)
    sim = fs.Simulator(
        sample_size=4, demes="constant", output_folder="sims",
        discoal_path="discoal_copy", locus_length=10_000,
    )
    assert sim.discoal_path == str(tmp_path / "discoal_copy")
    os.makedirs("sims/neutral")
    out = sim.neutral(5.0, 5.0, "constant", 1, (1, 2))
    with gzip.open(out, "rt") as fh:
        assert "//" in fh.read()


def test_missing_discoal_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not an executable file"):
        fs.Simulator(
            sample_size=4, demes="constant", output_folder=str(tmp_path),
            discoal_path=str(tmp_path / "nope"),
        )


# --- F10 ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kw, option",
    [
        (dict(sample_size=0), "sample_size"),
        (dict(sample_size=1), "sample_size"),
        (dict(eaf=[0.7, 1.5]), "eaf"),
        (dict(saf=[0.0, 0.6]), "saf"),
        (dict(s=[0.05, 0.01]), "s"),
        (dict(time=[500, 100]), "time"),
        (dict(x=1.2), "x"),
        (dict(recombination_rate={"dist": "fixed", "value": -1e-8}), "recombination_rate"),
        (dict(mutation_rate={"dist": "uniform", "min": 2e-8, "max": 1e-8}), "mutation_rate"),
        (dict(fixed_ratio=1.5), "fixed_ratio"),
    ],
)
def test_invalid_simulator_values_name_the_option(tmp_path, kw, option):
    out = tmp_path / "sims"
    sim = fs.Simulator(**{"sample_size": 10, "demes": "constant", "output_folder": str(out), **kw})
    with pytest.raises(ValueError, match=rf"^{option} \(--{option}\)"):
        sim.create_params()
    assert not out.exists()  # rejected before any folder or draw


def test_defaults_are_valid(tmp_path):
    fs.Simulator(sample_size=10, demes="constant", output_folder=str(tmp_path))._validate()


def test_failing_discoal_raises_and_writes_nothing(tmp_path):
    out = str(tmp_path / "sweep_1.ms.gz")
    # an end frequency above 1 makes discoal fail
    job = f"{fs.DISCOAL} 4 1 10000 -t 5 -r 5 -ws 0 -a 100 -x 0.5 -c 1.5 -d 1 2"
    with pytest.raises(RuntimeError, match="discoal failed"):
        fs.Simulator._run_discoal(job, out)
    assert not os.path.exists(out)
    ok = fs.Simulator._run_discoal(job.replace(" -c 1.5", " -c 0.8"), out)
    with gzip.open(ok, "rt") as fh:
        assert "//" in fh.read()


# --- F11, F13 -------------------------------------------------------------------------
def _rank_inputs(tmp_path, prefix):
    from tests.test_rank_merge import GENES, _write_predictions

    bed = tmp_path / f"genes_{prefix or 'num'}.bed"
    with open(bed, "w") as fh:
        for c, s, e, g in GENES:
            fh.write(f"{prefix}{c}\t{s}\t{e}\t{g}\t+\n")
    pred = tmp_path / "yri_predictions.txt"
    _write_predictions(pred, seed=0)
    return str(pred), str(bed)


def test_rank_accepts_chr_prefixed_bed(tmp_path, capfd):
    from flexsweep.utils import rank_probabilities

    pred, bed_num = _rank_inputs(tmp_path, "")
    _, bed_chr = _rank_inputs(tmp_path, "chr")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        a = rank_probabilities(pred, bed_num)
        b = rank_probabilities(pred, bed_chr)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    assert a.height == 6
    assert a.equals(b)
    assert not any("Coordinate system metadata" in str(w.message) for w in rec)
    assert "rows/s" not in capfd.readouterr().err  # polars-bio tqdm bars


def test_rank_without_shared_chromosome_raises(tmp_path):
    from flexsweep.utils import rank_probabilities

    pred, _ = _rank_inputs(tmp_path, "")
    bed = tmp_path / "chr5.bed"
    bed.write_text("5\t100\t200\tENSG09\t+\n")
    with pytest.raises(ValueError, match="no chromosome is shared"):
        rank_probabilities(pred, str(bed))


# --- F18, F19 -------------------------------------------------------------------------
def test_polarize_rejects_unknown_method_and_outgroup(tmp_path):
    from flexsweep import polarize
    from tests.test_polarize_swap import _write_inputs

    vcf, maf, _ = _write_inputs(str(tmp_path), n_sites=40)
    with pytest.raises(ValueError, match="unknown method"):
        polarize.polarize(maf, vcf, "sister,outgroup1", "foo", 2)
    with pytest.raises(RuntimeError, match="not found in MAF.*No_such_species"):
        polarize.polarize(maf, vcf, "sister,No_such_species", "kimura", 2)


# --- F25: polarize seeded its random starts from OS entropy; reruns differed -----------
@pytest.mark.parametrize("method", ["jc", "kimura"])
def test_polarize_reruns_are_identical(tmp_path, method):
    from flexsweep import polarize
    from tests.test_polarize_swap import OUTGROUPS, _write_inputs

    outs = []
    for run in ("a", "b"):
        d = tmp_path / run
        d.mkdir()
        vcf, maf, _ = _write_inputs(str(d))  # same seed: identical inputs
        polarize.polarize(maf, vcf, ",".join(OUTGROUPS), method, 5, str(d / "pol.vcf.gz"))
        inputs = {os.path.basename(p) for p in (vcf, maf)} | {"focal.vcf", "focal.vcf.gz.tbi"}
        outs.append({f.name: f.read_bytes() for f in sorted(d.iterdir())
                     if f.is_file() and f.name not in inputs})
    assert sorted(outs[0]) == sorted(outs[1]) and len(outs[0]) >= 2
    differ = [name for name in outs[0] if outs[0][name] != outs[1][name]]
    assert differ == [], differ


def test_split_maf_missing_contig_raises(tmp_path):
    from flexsweep import polarize
    from tests.test_polarize_swap import _write_inputs

    _, maf, _ = _write_inputs(str(tmp_path), n_sites=40)
    out = str(tmp_path / "split.maf.gz")
    with pytest.raises(RuntimeError, match="reference contig 'chr99'.*chr1"):
        polarize.maf_split(maf, out, "chr99")
    assert not os.path.exists(out)
    polarize.maf_split(maf, out, "chr1")
    assert os.path.getsize(out) > 0


# --- F24: DANN input image (N, W, C, S) built from the column names --------------------
# Oracle: every column holds a constant code(stat, window, center); cell [w, c, s] of the
# image must hold the code of {stat_s}_{windows[w]}_{centers[c]}, whatever the column
# order in the file. 2.0.1 reshaped the stat-major row straight to (W, C, S).

DA_STATS = ["h12", "ihs", "pi"]
DA_WINS, DA_CENS = (4000, 64000), (280000, 600000, 920000)


def _da_code(s, w, c):
    return 1000 * (s + 1) + 10 * DA_WINS.index(w) + DA_CENS.index(c)


def _da_toy(path, keys, regions=False, n_per_class=20):
    n = 2 * n_per_class
    cols = {
        "iter": [f"chr22:{1 + 10 * i}-{10 * i + 10}" for i in range(n)] if regions else np.arange(1, n + 1),
        "s": np.zeros(n), "t": np.zeros(n), "f_i": np.zeros(n), "f_t": np.zeros(n),
        "model": ["neutral"] * n_per_class + ["hard_old_complete"] * n_per_class,
    }
    for si, s in enumerate(DA_STATS):
        for w, c in keys:
            cols[f"{s}_{w}_{c}"] = np.full(n, float(_da_code(si, w, c)))
    pl.DataFrame(cols).write_parquet(path)
    return str(path)


def _expected_image():
    return np.array([[[_da_code(s, w, c) for s in range(len(DA_STATS))] for c in DA_CENS]
                     for w in DA_WINS], dtype=np.float32)


WINDOW_MAJOR = [(w, c) for w in DA_WINS for c in DA_CENS]
CENTER_MAJOR = [(w, c) for c in DA_CENS for w in DA_WINS]


@pytest.mark.parametrize("keys", [WINDOW_MAJOR, CENTER_MAJOR], ids=["window_major", "center_major"])
def test_dann_image_cells_hold_their_column(tmp_path, keys):
    from flexsweep.cnn import CNN

    m = CNN(source_data=_da_toy(tmp_path / "src.parquet", keys),
            target_data=_da_toy(tmp_path / "tgt.parquet", keys), seed=1)
    m.load_da_data(_stats=DA_STATS)
    want = _expected_image()
    for k in ("X_tgt", "src_neutral_tr", "src_sweep_tr", "val_X"):
        X = m.da_data[k]
        assert X.shape[1:] == want.shape, k
        assert np.array_equal(X, np.broadcast_to(want, X.shape)), k
    assert np.array_equal(m.windows, DA_WINS) and np.array_equal(m.center, DA_CENS)
    # the *_da_f models read (N, S, W*C, 1): stat s, position w*C + c
    F = CNN._stat_major(m.da_data["X_tgt"])
    assert F[0, 2, 1 * 3 + 2, 0] == _da_code(2, 64000, 920000)


def test_dann_predict_reads_the_same_cells(tmp_path):
    import tensorflow as tf

    from flexsweep.cnn import CNN

    w, c, s = 1, 2, 1  # 64000 bp window at 920 kb, ihs
    inp = tf.keras.Input((2, 3, 3))
    out = tf.keras.layers.Lambda(lambda x: tf.reshape(x[:, w, c, s], (-1, 1)) / 1e4)(inp)
    m = CNN(model=tf.keras.Model(inp, out),
            predict_data=_da_toy(tmp_path / "fvs_yri.parquet", CENTER_MAJOR, regions=True))
    pred = m.predict_da(_stats=DA_STATS)
    assert np.allclose(pred["prob_sweep"].to_numpy(), _da_code(s, 64000, 920000) / 1e4)


def test_dann_refuses_models_with_the_old_layout(tmp_path):
    import json

    from flexsweep.cnn import CNN

    (tmp_path / "model_da.keras").write_bytes(b"")
    old = {"stats": DA_STATS, "keys": [list(k) for k in WINDOW_MAJOR]}
    (tmp_path / "features.json").write_text(json.dumps(old))  # as saved by 2.0.1
    m = CNN(model=str(tmp_path / "model_da.keras"), predict_data="x.parquet")
    with pytest.raises(ValueError, match="2.0.1 or earlier.*Retrain"):
        m.predict_da(_stats=DA_STATS)
    (tmp_path / "features.json").unlink()  # older still: no features.json
    with pytest.raises(ValueError, match="Retrain"):
        m._check_dann_model()
    m._layout = old
    m._save_layout(str(tmp_path / "model_da.keras"), dann=True)
    m._check_dann_model()  # saved by this version: accepted
    assert json.loads((tmp_path / "features_da.json").read_text())["dann_layout"] == CNN.DANN_LAYOUT
    assert not (tmp_path / "features.json").exists()  # the CNN file name stays free


def test_a_cnn_trained_into_the_dann_folder_leaves_the_dann_model_usable(tmp_path):
    from flexsweep.cnn import CNN

    (tmp_path / "model_da.keras").write_bytes(b"")
    da = CNN(model=str(tmp_path / "model_da.keras"), predict_data="x.parquet")
    da._layout = {"stats": DA_STATS, "keys": [list(k) for k in WINDOW_MAJOR]}
    da._save_layout(str(tmp_path / "model_da.keras"), dann=True)
    cnn = CNN(model=str(tmp_path / "model.keras"), predict_data="x.parquet")
    cnn._layout = {"stats": DA_STATS[::-1], "keys": [list(k) for k in CENTER_MAJOR]}
    cnn._save_layout(str(tmp_path / "model.keras"))  # a CNN trained into the same folder
    da._check_dann_model()  # still a current DANN model
    da._check_layout(DA_STATS, WINDOW_MAJOR, "x", dann=True)  # its own layout, not the CNN's
    with pytest.raises(ValueError, match="features_da.json"):
        da._check_layout(DA_STATS[::-1], CENTER_MAJOR, "x", dann=True)
    cnn._check_layout(DA_STATS[::-1], CENTER_MAJOR, "x")  # the CNN reads features.json


def test_dann_rejects_a_geometry_that_is_not_a_grid(tmp_path):
    from flexsweep.cnn import CNN

    keys = WINDOW_MAJOR[:-1]  # one (window, center) pair missing
    m = CNN(source_data=_da_toy(tmp_path / "src.parquet", keys),
            target_data=_da_toy(tmp_path / "tgt.parquet", keys), seed=1)
    with pytest.raises(ValueError, match="every window at every center"):
        m.load_da_data(_stats=DA_STATS)


# --- main.py: F9, F14, F18, F22, F23, scan help; cnn.py: F3, F12 --------------------------


def _invoke(args, **kw):
    from click.testing import CliRunner

    from flexsweep.main import cli

    return CliRunner().invoke(cli, args, **kw)


def test_version_option():
    from importlib.metadata import version

    res = _invoke(["--version"])
    assert res.exit_code == 0 and version("flexsweep") in res.output


def test_input_error_is_one_line_unless_debug(tmp_path, monkeypatch):
    from tests.test_vcf_contig_names import _recombination_bins

    monkeypatch.delenv("FLEXSWEEP_DEBUG", raising=False)
    (tmp_path / "a").mkdir()
    res = _recombination_bins(tmp_path / "a", "SUPER__1", files=("a.vcf.gz", "b.vcf.gz"))
    assert res.exit_code == 1 and isinstance(res.exception, SystemExit)
    assert res.output.startswith("Error: ValueError:") and "Traceback" not in res.output
    monkeypatch.setenv("FLEXSWEEP_DEBUG", "1")
    (tmp_path / "b").mkdir()
    res = _recombination_bins(tmp_path / "b", "SUPER__1", files=("a.vcf.gz", "b.vcf.gz"))
    assert isinstance(res.exception, ValueError)


@pytest.mark.parametrize("args, opt", [
    (["recombination-bins", "--vcf_path", ".", "--bins", "0"], "--bins"),
    (["recombination-bins", "--vcf_path", ".", "--bins", "1"], "--bins"),
    (["polarize", "--vcf", "x.vcf.gz", "--maf", "x.maf", "--outgroups", "a", "--method", "bogus"], "--method"),
    (["polarize", "--vcf", "x.vcf.gz", "--maf", "x.maf", "--outgroups", "a", "--method", "jc",
      "--nrandom", "0"], "--nrandom"),
])
def test_bad_option_values_are_usage_errors(args, opt):
    res = _invoke(args)
    assert res.exit_code == 2 and f"Invalid value for '{opt}'" in res.output, res.output


def test_no_option_is_required_and_has_a_default():
    # click 8.1 (allowed by pyproject) asks for a required option even when it has a
    # default; fvs-vcf --help's own example omitted --suffix
    from flexsweep.main import cli

    try:  # click >= 8.2 marks "no default" with a sentinel, click 8.1 with None
        from click._utils import UNSET
    except ImportError:
        UNSET = None
    both = [f"{name} {p.opts[0]}" for name, cmd in cli.commands.items() for p in cmd.params
            if p.required and p.default is not None and p.default is not UNSET]
    assert both == []
    assert not next(p for p in cli.commands["fvs-vcf"].params if p.name == "suffix").required


def test_scan_help_lists_every_stat():
    from flexsweep.scan import available_stats

    words = set(_invoke(["scan", "--help"]).output.split())
    assert [s for s in available_stats() if s not in words] == []


def test_cnn_output_folder_created(tmp_path):
    from flexsweep.cnn import CNN

    CNN(model=str(tmp_path / "m.keras"), output_folder=str(tmp_path / "new" / "out"))
    assert (tmp_path / "new" / "out").is_dir()


@pytest.mark.parametrize("cmd", ["cnn", "dann"])
def test_geometry_options_warn_that_they_are_ignored(tmp_path, cmd):
    missing = str(tmp_path / "missing.parquet")
    data = ["--train_data", missing] if cmd == "cnn" else ["--source_data", missing,
                                                           "--target_data", missing]
    res = _invoke([cmd, *data, "--windows", "50000", "--output_folder", str(tmp_path / "o")])
    assert "--center, --windows and --step are ignored" in res.output, res.output
    assert res.exit_code == 1 and "missing.parquet" in res.output  # then the one-line error
    res = _invoke([cmd, *data, "--output_folder", str(tmp_path / "o")])
    assert "ignored" not in res.output


# --- user decisions 2026-12-05: polarize --seed; polarize/split-maf failures as one line ---
def test_polarize_cli_passes_the_seed(monkeypatch):
    import flexsweep as fs

    seen = []
    monkeypatch.setattr(fs.polarize, "polarize", lambda *a, **kw: seen.append(kw.get("seed")))
    base = ["polarize", "--vcf", "x.vcf.gz", "--maf", "x.maf", "--outgroups", "a", "--method", "jc"]
    assert _invoke(base).exit_code == 0 and _invoke(base + ["--seed", "7"]).exit_code == 0
    assert seen == [1, 7]
    res = _invoke(base + ["--seed", "-1"])
    assert res.exit_code == 2 and "Invalid value for '--seed'" in res.output, res.output


def test_polarize_cli_seed_matches_default_and_api(tmp_path):
    from flexsweep import polarize
    from tests.test_polarize_swap import OUTGROUPS, _write_inputs

    def outputs(d, inputs):
        return {f.name: f.read_bytes() for f in sorted(d.iterdir()) if f.is_file() and f.name not in inputs}

    outs = {}
    for run, extra in (("default", []), ("seed1", ["--seed", "1"]), ("seed3", ["--seed", "3"]), ("api3", None)):
        d = tmp_path / run
        d.mkdir()
        vcf, maf, _ = _write_inputs(str(d))  # same seed: identical inputs
        inputs = {os.path.basename(p) for p in (vcf, maf)} | {"focal.vcf", "focal.vcf.gz.tbi"}
        if extra is None:
            polarize.polarize(maf, vcf, ",".join(OUTGROUPS), "kimura", 5, seed=3)
        else:
            res = _invoke(["polarize", "--vcf", vcf, "--maf", maf, "--outgroups", ",".join(OUTGROUPS),
                           "--method", "kimura", "--nrandom", "5", *extra])
            assert res.exit_code == 0, res.output
        outs[run] = outputs(d, inputs)
    assert len(outs["default"]) >= 2
    assert outs["seed1"] == outs["default"]
    assert outs["seed3"] == outs["api3"]


def test_polarize_and_split_maf_failures_are_one_error_line(tmp_path):
    from tests.test_polarize_swap import _write_inputs

    vcf, maf, _ = _write_inputs(str(tmp_path), n_sites=40)
    cases = [
        (["polarize", "--vcf", vcf, "--maf", maf, "--outgroups", "sister,No_such_species",
          "--method", "kimura"], "Error: polarization failed: outgroup(s) not found in MAF"),
        (["split-maf", "--maf", maf, "--contig", "chr99", "--outdir", str(tmp_path / "s")],
         "Error: split-maf failed: no MAF block"),
        (["split-maf", "--maf", str(tmp_path / "none.maf.gz"), "--contig", "chr1"],
         "Error: MAF file not found:"),
    ]
    for args, msg in cases:
        res = _invoke(args)
        assert res.exit_code == 1, res.output
        assert msg in res.output and "Aborted" not in res.output, res.output
        assert sum(line.startswith("Error") for line in res.output.splitlines()) == 1, res.output


# --- adversarial check 2026-12-05: rank with numeric chromosomes, BED layout, saf/eaf rule --
def test_rank_accepts_numeric_prediction_chromosomes(tmp_path):
    from flexsweep.utils import rank_probabilities

    pred, bed = _rank_inputs(tmp_path, "")
    num = tmp_path / "num_predictions.txt"
    pl.read_csv(pred).with_columns(pl.col("chr").str.replace("^chr", "")).write_csv(num)
    assert pl.read_csv(num)["chr"].dtype.is_integer()  # what polars infers on its own
    a, b = rank_probabilities(pred, bed), rank_probabilities(str(num), bed)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    assert a.height == 6 and a.equals(b)


def test_feature_bed_with_other_columns_is_a_value_error(tmp_path):
    from flexsweep.utils import rank_probabilities
    from tests.test_rank_merge import GENES

    pred, _ = _rank_inputs(tmp_path, "")
    bed6 = tmp_path / "genes6.bed"
    with open(bed6, "w") as fh:
        for c, s, e, g in GENES:
            fh.write(f"chr{c}\t{s}\t{e}\t{g}\t0\t+\n")
    with pytest.raises(ValueError, match="not a 5-column tab-separated BED"):
        rank_probabilities(pred, str(bed6))
    hdr = tmp_path / "genes_hdr.bed"  # a header line: one line of message, no polars hints
    hdr.write_text("#chrom\tstart\tend\tgene\tstrand\n" + (tmp_path / "genes_num.bed").read_text())
    with pytest.raises(ValueError, match="not a 5-column tab-separated BED") as e:
        rank_probabilities(pred, str(hdr))
    assert "\n" not in str(e.value), str(e.value)


@pytest.mark.parametrize("kw", [dict(fixed_ratio=1, saf=[0.1, 0.6]), dict(saf=[0.0, 0.5])])
def test_saf_eaf_rule_only_where_both_are_drawn(tmp_path, kw):
    sim = fs.Simulator(sample_size=10, demes="constant", output_folder=str(tmp_path), **kw)
    sim._validate()


# --- adversarial check 2026-12-05 (user decisions): wrapper catches polars and OS errors ---
def test_wrapper_turns_polars_and_os_errors_into_one_line(monkeypatch):
    import click
    from click.testing import CliRunner

    from flexsweep.main import _UserErrorGroup

    errors = {
        "polars": pl.exceptions.ComputeError("bad file\n\nResolved plan until failure: ..."),
        "exists": FileExistsError(17, "File exists", "out"),
        "denied": PermissionError(13, "Permission denied", "out"),
        "bug": TypeError("a bug"),
    }

    @click.group(cls=_UserErrorGroup)
    def g():
        pass

    @g.command()
    @click.argument("kind")
    def boom(kind):
        raise errors[kind]

    monkeypatch.delenv("FLEXSWEEP_DEBUG", raising=False)
    for kind, first in (("polars", "Error: ComputeError: bad file"),
                        ("exists", "Error: FileExistsError: [Errno 17] File exists: 'out'"),
                        ("denied", "Error: PermissionError: [Errno 13] Permission denied: 'out'")):
        res = CliRunner().invoke(g, ["boom", kind])
        errs = [line for line in res.output.splitlines() if line.startswith("Error")]
        assert res.exit_code == 1 and errs == [first], res.output
        assert "Resolved plan" not in res.output and "Traceback" not in res.output
    assert isinstance(CliRunner().invoke(g, ["boom", "bug"]).exception, TypeError)  # a bug
    monkeypatch.setenv("FLEXSWEEP_DEBUG", "1")
    assert isinstance(CliRunner().invoke(g, ["boom", "polars"]).exception, pl.exceptions.ComputeError)


def test_rank_on_a_file_that_is_not_predictions_is_one_error_line(tmp_path, monkeypatch):
    monkeypatch.delenv("FLEXSWEEP_DEBUG", raising=False)
    _, bed = _rank_inputs(tmp_path, "")
    tsv = tmp_path / "yri.ihs.txt"
    tsv.write_text("pos\tihs\n100\t1.2\n")  # a scan table given as predictions
    res = _invoke(["rank", "--prediction", str(tsv), "--feature_coordinates", bed,
                   "--output", str(tmp_path / "r.txt")])
    errs = [line for line in res.output.splitlines() if line.startswith("Error")]
    assert res.exit_code == 1 and len(errs) == 1 and "Traceback" not in res.output, res.output
    assert errs[0].startswith("Error: ColumnNotFoundError:"), res.output
