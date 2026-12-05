Outlier scan
============

``flexsweep scan`` is a standalone positive-selection scan independent of the
CNN/DANN pipeline. It computes one or more selection statistics from VCF data
and assigns each locus an empirical p-value based on the genome-wide
distribution of that statistic. No neutral simulations are required.

How it works
------------

Each statistic is computed at its natural resolution — per-SNP statistics
(iHS, nSL, etc.) produce one value per polymorphic site; sliding-window
statistics (H12, LASSI, etc.) produce one value per window. Once all contigs
are processed, raw values from the entire genome are pooled and ranked
together to produce genome-wide empirical p-values.

Empirical p-values
~~~~~~~~~~~~~~~~~~

For each statistic an empirical p-value is assigned following the
empirical outlier approach (`Akey 2009 <https://doi.org/10.1101/gr.086652.108>`_):

.. math::

   p_i = \frac{\mathrm{rank}(-x_i)}{N_{\mathrm{valid}}}

where rank is computed on the negative value so that the **largest** statistic
gets the **smallest** p-value (rank 1 → p ≈ 0, outlier). :math:`N_{\mathrm{valid}}`
is the count of non-NaN loci. NaN values are excluded from the ranking and do
not contribute to :math:`N_{\mathrm{valid}}`.

For **signed statistics** (iHS, nSL, Tajima's D, Fay-Wu H, Zeng E), ranking
is done on :math:`|x_i|` before convert to negative, so that extreme values at both tails
are flagged as outliers.

The output column is named ``{stat}_pvalue``. A value close to 0 means the
locus is among the most extreme in the genome for that statistic.

.. note::

   The empirical p-value is not an analytical p-value. It reflects the
   position of a locus within *this* genome's distribution; it does not
   correspond to a controlled false-positive rate.


Command line and Python interface
---------------------------------

.. code-block:: bash

    flexsweep scan \
        --vcf_path yri_vcfs \
        --out_prefix results/yri \
        --stats ihs,nsl,h12,raisd \
        --nthreads 8

.. code-block:: python

    from flexsweep.scan import scan

    results = scan("yri_vcfs", "results/yri", stats=["ihs", "nsl", "h12", "raisd"], nthreads=8)
    results["ihs"]   # Polars DataFrame with an ihs_pvalue column

``--vcf_path`` is a folder of per-chromosome VCFs (:ref:`vcf-requirements`). The scan
writes one file per statistic, ``results/yri.<stat>.txt``, at the statistic's own
resolution (:ref:`scan-output`). Options are listed in :ref:`scan-cli`; statistic
parameters in :ref:`scan-window-mode` and the tables below.

.. note::

   **Temporary disk space.** All chromosomes are loaded and processed in a single
   joblib task pool, and joblib writes the large haplotype arrays to a temporary
   folder until the pool finishes. By default (``--tmp_dir`` unset) Flex-sweep keeps
   joblib's own choice: the folder in ``JOBLIB_TEMP_FOLDER`` if set, otherwise
   ``/dev/shm``, otherwise the system temporary folder (``TMPDIR``, typically
   ``/tmp``). If a genome-wide scan fails with
   ``OSError: [Errno 28] No space left on device``, point the temporary files to a
   larger disk:

   .. code-block:: bash

       flexsweep scan --vcf_path yri_vcfs --out_prefix results/yri --stats ihs \
           --tmp_dir /path/to/large/disk/tmp
       # or, for any flexsweep command
       export JOBLIB_TEMP_FOLDER=/path/to/large/disk/tmp

   ``--tmp_dir`` (``tmp_dir=`` in Python) takes precedence over ``JOBLIB_TEMP_FOLDER``.

Available statistics
--------------------

Per-SNP statistics
~~~~~~~~~~~~~~~~~~

One score per polymorphic site. No sliding window.

.. list-table::
   :header-rows: 1
   :widths: 15 20 65

   * - Key
     - Rank column
     - Description
   * - ``ihs``
     - ``ihs``
     - Integrated haplotype score (`Voight et al. 2006 <https://doi.org/10.1371/journal.pbio.0040072>`_). Detects incomplete
       hard sweeps via extended haplotype homozygosity. Normalized within
       DAF bins. Configurable: ``min_maf`` (0.05), ``include_edges`` (False),
       ``gap_scale`` (20000), ``max_gap`` (200000).
   * - ``nsl``
     - ``nsl``
     - Number of segregating sites by length (`Ferrer-Admetlla et al. 2014 <https://doi.org/10.1093/molbev/msu077>`_).
       Robust alternative to iHS; no genetic map required. Normalized within
       DAF bins. Configurable: ``min_maf`` (0.05).
   * - ``isafe``
     - ``isafe``
     - Identifying the favored allele in a sweep (`Akbari et al. 2018 <https://doi.org/10.1038/nmeth.4606>`_).
       Pinpoints the causal mutation within a detected sweep region. Runs on
       non-overlapping regions. Configurable: ``region_size_bp`` (1000000),
       ``isafe_window`` (300), ``isafe_step`` (150), ``top_k`` (1),
       ``max_rank`` (15).
   * - ``dind``
     - ``dind``
     - Derived intra-allelic nucleotide diversity ratio (`Barreiro et al.
       2009 <https://doi.org/10.1371/journal.pgen.1000562>`_). Configurable: ``window_size`` (50000), ``min_focal_freq``
       (0.25), ``max_focal_freq`` (0.95).
   * - ``high_freq``
     - ``high_freq``
     - Frequency of high-frequency derived variants in a focal window
       (`Lauterbur et al. 2023 <https://doi.org/10.1093/molbev/msad139>`_). Configurable: ``window_size`` (50000),
       ``min_focal_freq`` (0.25), ``max_focal_freq`` (0.95).
   * - ``low_freq``
     - ``low_freq``
     - Frequency of low-frequency derived variants in a focal window
       (`Lauterbur et al. 2023 <https://doi.org/10.1093/molbev/msad139>`_). Configurable: ``window_size`` (50000),
       ``min_focal_freq`` (0.25), ``max_focal_freq`` (0.95).
   * - ``s_ratio``
     - ``s_ratio``
     - Ratio of segregating sites on derived vs. ancestral haplotypes
       (`Lauterbur et al. 2023 <https://doi.org/10.1093/molbev/msad139>`_). Configurable: ``window_size`` (50000),
       ``min_focal_freq`` (0.25), ``max_focal_freq`` (0.95).
   * - ``hapdaf_o``
     - ``hapdaf_o``
     - Haplotype-derived allele frequency, other background (`Lauterbur et al.
       2023 <https://doi.org/10.1093/molbev/msad139>`_). Configurable: ``window_size`` (50000), ``min_focal_freq``
       (0.25), ``max_focal_freq`` (0.95), ``max_ancest_freq`` (0.25),
       ``min_tot_freq`` (0.25).
   * - ``hapdaf_s``
     - ``hapdaf_s``
     - Haplotype-derived allele frequency, sweep background (`Lauterbur et al.
       2023 <https://doi.org/10.1093/molbev/msad139>`_). Stricter ancestral-frequency thresholds than ``hapdaf_o``.
       Configurable: ``window_size`` (50000), ``min_focal_freq`` (0.25),
       ``max_focal_freq`` (0.95), ``max_ancest_freq`` (0.10),
       ``min_tot_freq`` (0.10).
   * - ``hscan``
     - ``hscan``
     - Average pairwise haplotype homozygosity tract length H(x)
       (`h-scan <https://messerlab.org/resources/>`_, Messer; evaluated in
       `Schlamp et al. 2016 <https://doi.org/10.1111/mec.13485>`_). Measures
       the mean shared haplotype block length across all
       sample pairs; detects hard and soft sweeps. Configurable:
       ``max_gap`` (200000), ``dist_mode`` (0), ``hscan_step`` (1).

       Use ``hscan_step`` (not ``step``) to control scan resolution; ``step``
       is a shared SNP-window parameter and is not used by hscan.

Sliding SNP-window statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One score per window of a fixed number of SNPs.

.. list-table::
   :header-rows: 1
   :widths: 15 12 12 12 49

   * - Key
     - Rank column
     - Default window
     - Default step
     - Description
   * - ``haf``
     - ``haf``
     - 201 SNPs
     - 10 SNPs
     - Haplotype allele frequency (`Ronen et al. 2015 <https://doi.org/10.1371/journal.pgen.1005527>`_). Mean pairwise
       haplotype similarity across a SNP window. Configurable via shared
       ``w_size`` and ``step``.
   * - ``h12``
     - ``h12``
     - 200 SNPs
     - 10 SNPs
     - H12 haplotype homozygosity (`Garud et al. 2015 <https://doi.org/10.1371/journal.pgen.1005004>`_). Combines the two most
       common haplotype frequencies. Configurable via shared ``w_size`` and
       ``step``.
   * - ``garud``
     - ``h12``
     - 200 SNPs
     - 10 SNPs
     - Full Garud statistics: H1, H12, H2/H1 (`Garud et al. 2015 <https://doi.org/10.1371/journal.pgen.1005004>`_).
       Configurable via shared ``w_size`` and ``step``.
   * - ``lassi``
     - ``T_m``
     - 201 SNPs
     - 10 SNPs
     - Composite likelihood sweep scan using the haplotype frequency spectrum
       (`Harris & DeGiorgio 2020 <https://doi.org/10.1093/molbev/msaa115>`_).
       Configurable: ``K_truncation`` (10),
       ``sweep_mode`` (4), and shared ``w_size``, ``step``.
   * - ``raisd``
     - ``mu_total``
     - 50 SNPs
     - 1 SNP
     - RAiSD μ composite statistic combining SFS, SNP density variation, and
       LD (`Alachiotis & Pavlidis 2018 <https://doi.org/10.1038/s42003-018-0085-8>`_). Configurable: ``window_size`` (50).
       Additional output columns: ``mu_var``, ``mu_sfs``, ``mu_ld``.

Sliding bp-window statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One score per physical window. All configurable via shared ``w_size_bp``
(default 1 Mb) and ``step_bp`` (default 10 kb), except ``omega``, ``zns``,
``beta``, and ``ncd`` which have their own narrower defaults.

.. list-table::
   :header-rows: 1
   :widths: 15 10 10 10 55

   * - Key
     - Rank column
     - Default window
     - Default step
     - Description
   * - ``tajima_d``
     - ``tajima_d``
     - 1 Mb
     - 10 kb
     - Tajima's D (`Tajima 1989 <https://doi.org/10.1093/genetics/123.3.585>`_). SFS-based test; negative values signal
       directional selection. Signed stat — ranked by ``abs(value)``.
   * - ``pi``
     - ``pi``
     - 1 Mb
     - 10 kb
     - Nucleotide diversity θ\ :sub:`π` per bp (per accessible bp with
       ``--accessibility_mask``).
   * - ``theta_w``
     - ``theta_w``
     - 1 Mb
     - 10 kb
     - Watterson's θ\ :sub:`W` per bp (per accessible bp with
       ``--accessibility_mask``).
   * - ``fay_wu_h``
     - ``fay_wu_h``
     - 1 Mb
     - 10 kb
     - Fay & Wu's H (`Fay & Wu 2000 <https://doi.org/10.1093/genetics/155.3.1405>`_). Sensitive to high-frequency derived
       alleles. Signed stat — ranked by ``abs(value)``.
   * - ``zeng_e``
     - ``zeng_e``
     - 1 Mb
     - 10 kb
     - Zeng's E (`Zeng et al. 2006 <https://doi.org/10.1534/genetics.106.061432>`_). Signed stat — ranked by ``abs(value)``.
   * - ``achaz_y``
     - ``achaz_y``
     - 1 Mb
     - 10 kb
     - Achaz Y (`Achaz 2009 <https://doi.org/10.1534/genetics.109.104042>`_). Robust to sequencing errors.
   * - ``fuli_d``
     - ``fuli_d``
     - 1 Mb
     - 10 kb
     - Fu & Li's D (`Fu & Li 1993 <https://doi.org/10.1093/genetics/133.3.693>`_).
   * - ``fuli_d_star``
     - ``fuli_d_star``
     - 1 Mb
     - 10 kb
     - Fu & Li's D* (no outgroup required).
   * - ``fuli_f``
     - ``fuli_f``
     - 1 Mb
     - 10 kb
     - Fu & Li's F (`Fu & Li 1993 <https://doi.org/10.1093/genetics/133.3.693>`_).
   * - ``fuli_f_star``
     - ``fuli_f_star``
     - 1 Mb
     - 10 kb
     - Fu & Li's F* (no outgroup required).
   * - ``neutrality``
     - ``tajima_d``
     - 1 Mb
     - 10 kb
     - Composite: Tajima's D, π, θ\ :sub:`W`, Fay-Wu H in one pass.
       Ranked by ``abs(tajima_d)``.
   * - ``omega``
     - ``omega_max``
     - 100 kb
     - 10 kb
     - Kim & Nielsen's ω (`Kim & Nielsen 2004 <https://doi.org/10.1534/genetics.103.025387>`_). LD patterns around a putative
       sweep centre.
   * - ``zns``
     - ``zns``
     - 100 kb
     - 10 kb
     - Kelly's Z\ :sub:`nS` (`Kelly 1997 <https://doi.org/10.1093/genetics/146.3.1197>`_). Mean pairwise r² across all SNP
       pairs in a window.
   * - ``beta``
     - ``beta1``
     - 50 kb
     - 5 kb
     - Beta1 statistic for balancing selection (`Siewert & Voight 2017
       <https://doi.org/10.1093/molbev/msx209>`_; standardised form in
       `Siewert & Voight 2020 <https://doi.org/10.1093/gbe/evaa013>`_).
       Configurable: ``m`` (0.1).
   * - ``ncd``
     - ``ncd1``
     - 3 kb
     - 1.5 kb
     - NCD1 for balancing selection (`Bitarello et al. 2018 <https://doi.org/10.1093/gbe/evy054>`_). Configurable:
       ``tf`` (0.5), ``w`` (3000), ``minIS`` (2).

.. warning::

   ``beta`` and ``ncd`` follow their original publications but are not evaluated in
   Flex-sweep. Before interpreting their outliers, evaluate them with simulations of
   your own population and study design.

.. _scan-window-mode:

Window mode
~~~~~~~~~~~

Window statistics need a definition of "window". Flex-sweep supports two:

* **SNP windows** (``snp``): a fixed number of consecutive SNPs, sliding by a fixed
  number of SNPs. Every window holds the same amount of data, whatever the local SNP
  density.
* **Physical windows** (``bp``): a fixed length in base pairs, sliding by a fixed
  number of base pairs. Every window covers the same stretch of sequence, but the
  number of SNPs in it varies with mutation rate, diversity and filtering.

In both modes only full windows are scored: windows start at the first SNP and stop
at the last full window, so no window runs past the last SNP of a chromosome. Each
window is reported at its centre (``positions``): the middle SNP for SNP windows,
``start + w_size_bp/2`` for bp windows; RAiSD uses the midpoint of the first and last
SNP and LASSI/saltiLASSI the median SNP position. A chromosome whose SNPs span less
than one window gives no rows for that statistic and a warning.

Haplotype statistics (HAF, H12/Garud's H, LASSI, saltiLASSI, RAiSD) use SNP windows.
Their value depends on how many SNPs define a haplotype: in a physical window, a region
with few SNPs (low diversity, heavy masking) has fewer distinct haplotypes and higher
haplotype homozygosity even without selection, so SNP density would be mistaken for a
sweep signal. Fixing the number of SNPs removes that dependence. Site frequency spectrum
statistics (Tajima's D, Fay and Wu's H, Zeng's E, Fu and Li's tests, :math:`\pi`,
:math:`\theta_W`) and the LD statistics :math:`\omega` and :math:`Z_{nS}` use physical
windows, because they are normalised per site or per window and are compared along a
fixed physical scale.

Defaults (``window_mode="auto"``):

.. list-table::
   :header-rows: 1
   :widths: 40 12 24 24

   * - Statistics
     - Mode
     - Window
     - Step
   * - ``haf``, ``lassi``, ``lassip``
     - snp
     - 201 SNPs (``--w_size``)
     - 10 SNPs (``--step``)
   * - ``h12``, ``garud``
     - snp
     - 200 SNPs
     - 10 SNPs
   * - ``raisd``
     - snp
     - 50 SNPs (``--raisd_window``)
     - 1 SNP
   * - ``tajima_d``, ``pi``, ``theta_w``, ``fay_wu_h``, ``zeng_e``, ``achaz_y``,
       ``fuli_f``, ``fuli_f_star``, ``fuli_d``, ``fuli_d_star``, ``neutrality``
     - bp
     - 1 Mb (``--w_size_bp``)
     - 10 kb (``--step_bp``)
   * - ``omega``, ``zns``
     - bp
     - 100 kb
     - 10 kb
   * - ``beta``
     - bp
     - 50 kb
     - 5 kb

``--window_mode snp`` or ``--window_mode bp`` (``window_mode=`` in Python) forces one
mode on all window statistics, with the window and step taken from ``--w_size`` and
``--step`` or ``--w_size_bp`` and ``--step_bp``. Per-SNP statistics (iHS, nSL, iSAFE,
DIND, hapDAF, Sratio, high/low frequency, H-scan) have no window mode; DIND, hapDAF,
Sratio and the high/low frequency statistics summarise a focal region of
``--window_size`` bp (50 kb by default) around each SNP.

``stat_params("<key>")`` prints the parameters a statistic accepts.


.. _scan-normalization:

Normalization
-------------

Statistics sensitive to allele frequency (iHS, nSL, DIND, high_freq,
low_freq, s_ratio, hapdaf_o, hapdaf_s) are z-scored within genome-wide DAF
bins before p-values are computed. This removes the frequency-dependent bias
that would otherwise cause high-frequency SNPs to dominate outlier lists.

**DAF-only normalization** (default):

1. Assign each SNP to one of 50 DAF bins of width 0.02: (0, 0.02], (0.02, 0.04],
   ..., (0.98, 1].
2. Within each bin: z-score = (value − mean) / std. Bins with fewer than 2
   SNPs are left as NaN.

**Joint DAF × recombination rate normalization** (when ``recombination_map``
and ``r_bins`` are both set):

The genome is additionally stratified by recombination rate. Each SNP is
assigned to a (DAF bin, recomb rate bin) cell and z-scored within that cell.
Haplotype statistics such as iHS and nSL correlate with the local recombination rate,
so low-recombination regions would otherwise dominate the outlier tail. Normalising
within joint allele-frequency and recombination-rate strata follows
`Johnson and Voight 2018 <https://doi.org/10.1038/s41559-018-0478-6>`_, who normalised
iHS within 50 derived allele frequency bins x 10 local recombination-rate bins.

.. warning::

   Joint DAF x recombination-rate normalization is not fully evaluated in Flex-sweep: we
   have not measured with simulations how it changes the outlier tail. Before relying on
   it, evaluate it with simulations of your own population and recombination map.

To enable it, pass both ``recombination_map`` and ``r_bins``, the recombination-rate
bin edges in cM/Mb. First compute equal-frequency edges (deciles by default) from your
own VCFs and map with ``flexsweep recombination-bins``:

.. code-block:: bash

    flexsweep recombination-bins --vcf_path data/vcf/ --recombination_map decode --bins 10
    # Recombination bins: 0.37,0.55,0.71,0.87,1.05,1.26,1.53,1.88,2.46,6.1

and pass the printed edges to the scan. The edges in these examples are the deCODE
genome-wide deciles used for the 1000 Genomes analyses; compute your own for other
data:

.. code-block:: bash

    flexsweep scan \
        --vcf_path data/vcf/ \
        --out_prefix results/YRI \
        --stats ihs,nsl \
        --recombination_map decode \
        --r_bins 0.37,0.55,0.71,0.87,1.05,1.26,1.53,1.88,2.46,6.10 \
        --nthreads 4

.. code-block:: python

    results = scan(
        "data/vcf/",
        "results/YRI",
        stats=["ihs", "nsl"],
        recombination_map="decode",
        r_bins=[0.37, 0.55, 0.71, 0.87, 1.05, 1.26, 1.53, 1.88, 2.46, 6.10],
    )

.. note::

   Passing only ``recombination_map`` without ``r_bins`` uses DAF-only
   normalization with genetic-distance windows for T3 stats (dind, hapdaf,
   s_ratio). Set ``r_bins`` explicitly to enable joint normalization.


Multi-contig usage
------------------

Pass a directory to ``--vcf_path`` to process all ``*.vcf.gz`` / ``*.bcf.gz``
files. The scan uses a two-step approach:

1. Each contig is processed independently; raw unranked values are
produced for every requested statistic.

2. Results from all contigs are concatenated per statistic.
Normalization and empirical p-values are computed across all contigs together,
ensuring p-values reflect the true genome-wide distribution.

.. code-block:: bash

    flexsweep scan \
        --vcf_path data/vcf/ \
        --out_prefix results/YRI \
        --stats ihs,nsl,h12 \
        --recombination_map decode \
        --nthreads 4


.. _scan-cli:

CLI reference
-------------

.. code-block:: text

    flexsweep scan [OPTIONS]

.. list-table::
   :header-rows: 1
   :widths: 25 12 63

   * - Option
     - Default
     - Description
   * - ``--vcf_path PATH``
     - required
     - Directory of ``*.vcf.gz`` files (one per chromosome/contig).
   * - ``--out_prefix PREFIX``
     - required
     - Output prefix. Writes ``{PREFIX}.{stat}.txt`` for each stat.
   * - ``--stats LIST``
     - required
     - Comma-separated stat keys, e.g. ``ihs,nsl,h12,raisd``.
   * - ``--w_size INT``
     - 201
     - SNP-count window size for SNP-mode stats.
   * - ``--step INT``
     - 10
     - SNP step size for SNP-mode stats.
   * - ``--w_size_bp INT``
     - 1000000
     - Physical window size (bp) for bp-mode stats.
   * - ``--step_bp INT``
     - 10000
     - Physical step size (bp) for bp-mode stats.
   * - ``--window_mode``
     - auto
     - ``auto`` uses per-stat defaults; ``snp`` forces SNP-count windows;
       ``bp`` forces physical bp windows for all window stats.
   * - ``--min_maf FLOAT``
     - 0.05
     - Minimum minor allele frequency for iHS and nSL.
   * - ``--window_size INT``
     - 50000
     - Focal window size (bp) for per-SNP stats (dind, hapdaf_o,
       hapdaf_s, s_ratio, high_freq, low_freq).
   * - ``--recombination_map PATH``
     - None
     - TSV recombination map (chr, start, end, cm_mb, cm). Enables
       genetic-distance windows for T3 stats.
   * - ``--r_bins LIST``
     - None
     - Comma-separated recombination-rate bin edges (cM/Mb) for joint
       DAF x recombination-rate normalization (Johnson and Voight 2018 used 10
       recombination-rate bins). Compute them with ``flexsweep recombination-bins``.
       Requires ``--recombination_map``.
   * - ``--min_rate FLOAT``
     - 0.0
     - With ``--r_bins``, drop windows below this recombination rate (cM/Mb) from the
       recombination-bin table. No SNP is dropped: each SNP takes the bin of the
       nearest kept window, so the normalized values change but not the rows.
   * - ``--K_truncation INT``
     - 10
     - K truncation for LASSI (number of HFS classes).
   * - ``--sweep_mode INT``
     - 4
     - Sweep spectral model for LASSI (1–5; 4 = Gaussian decay).
   * - ``--raisd_window INT``
     - 50
     - SNP window size for RAiSD.
   * - ``--nthreads INT``
     - 1
     - Number of parallel workers.
   * - ``--tmp_dir PATH``
     - joblib default
     - Folder for joblib's temporary array files. Default order:
       ``JOBLIB_TEMP_FOLDER``, then ``/dev/shm``, then ``/tmp``. All chromosomes
       share one task pool, so point it (or ``JOBLIB_TEMP_FOLDER``) to a large disk
       when ``/tmp`` is small.
   * - ``--accessibility_mask PATH``
     - none
     - BED of regions to exclude, GIAB convention, all chromosomes. SNPs inside it
       are dropped, and ``pi`` and ``theta_w`` (also in ``neutrality``) are divided by
       the accessible bases of each window instead of its length. See
       :ref:`accessibility-mask`.
   * - ``--min_accessible FLOAT``
     - 0.6
     - With ``--accessibility_mask``: sliding windows with a smaller accessible
       fraction are left out of the window-statistic tables.

Examples:

.. code-block:: bash

    # iHS + nSL on a single chromosome
    flexsweep scan \
        --vcf_path data/vcf/ \
        --out_prefix results/YRI.chr22 \
        --stats ihs,nsl

    # H12 + RAiSD with custom SNP window
    flexsweep scan \
        --vcf_path data/vcf/ \
        --out_prefix results/YRI.chr22 \
        --stats h12,raisd \
        --w_size 400 \
        --nthreads 4

    # SFS statistics using physical bp windows
    flexsweep scan \
        --vcf_path data/vcf/ \
        --out_prefix results/YRI.chr22 \
        --stats tajima_d,fay_wu_h,zeng_e,omega

    # DIND + HapDAF with a larger focal window
    flexsweep scan \
        --vcf_path data/vcf/ \
        --out_prefix results/YRI.chr22 \
        --stats dind,hapdaf_o,hapdaf_s \
        --window_size 100000 \
        --recombination_map decode

    # Genome-wide scan with joint DAF x recombination-rate normalization;
    # r_bins from: flexsweep recombination-bins --vcf_path data/vcf/ --recombination_map decode
    flexsweep scan \
        --vcf_path data/vcf/ \
        --out_prefix results/YRI \
        --stats ihs,nsl,h12,raisd \
        --recombination_map decode \
        --r_bins 0.37,0.55,0.71,0.87,1.05,1.26,1.53,1.88,2.46,6.10 \
        --nthreads 4


.. _scan-python-api:

Python API
----------

.. code-block:: python

    from flexsweep.scan import scan, available_stats, stat_params

    # List all available stat keys
    print(available_stats())

    # Inspect default parameters for all stats
    stat_params()

    # Inspect a single stat — shows rank_col, resolution, window_mode,
    # default_window, default_step, shared_params, and stat_params
    stat_params("h12")
    # {'h12': {'rank_col': 'h12', 'resolution': 'window', 'window_mode': 'snp',
    #          'default_window': '200 SNPs', 'default_step': '10 SNPs', ...}}

    stat_params("hscan")
    # {'hscan': {'rank_col': 'hscan', 'resolution': 'snp',
    #            'window_mode': 'n/a (per-SNP stat)',
    #            'stat_params': {'max_gap': 200000, 'dist_mode': 0,
    #                            'hscan_step': 1}, ...}}

    # Basic scan
    results = scan(
        "data/vcf/",
        "results/YRI",
        stats=["ihs", "nsl", "h12", "raisd"],
        min_maf=0.05,
        recombination_map="decode",
        nthreads=4,
    )
    # results["ihs"]   → Polars DataFrame, SNP resolution, ihs_pvalue column
    # results["raisd"] → Polars DataFrame, window resolution, mu_total_pvalue column

    # Joint DAF x recombination-rate normalization; r_bins computed beforehand
    # with `flexsweep recombination-bins` on the same VCFs and map
    results_rbins = scan(
        "data/vcf/",
        "results/YRI_rbins",
        stats=["ihs", "nsl"],
        recombination_map="decode",
        r_bins=[0.37, 0.55, 0.71, 0.87, 1.05, 1.26, 1.53, 1.88, 2.46, 6.10],
        nthreads=4,
    )

    # Per-stat parameter overrides via config dict
    results_cfg = scan(
        "data/vcf/",
        "results/YRI_cfg",
        stats=["raisd", "hscan"],
        config={
            "raisd":  {"window_size": 100},
            "hscan":  {"hscan_step": 5, "max_gap": 100_000},
        },
        nthreads=4,
    )


.. _scan-output:

Output format
-------------

Each statistic writes one tab-separated file ``{out_prefix}.{stat}.txt``:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Column
     - Description
   * - ``chr``
     - Chromosome, with the name in the VCF, for every statistic.
   * - ``positions``
     - Genomic position (bp). SNP stats: SNP position. Window stats: centre
       of window.
   * - ``daf``
     - Derived allele frequency (iHS, nSL, DIND, HapDAF, s_ratio, iSAFE).
   * - ``n_snps``
     - Number of SNPs in window (window stats only).
   * - ``{stat_col}``
     - Main statistic value (after DAF normalization for iHS/nSL/dind/hapdaf/
       s_ratio).
   * - ``{stat_col}_pvalue``
     - Empirical p-value: rank(−value) / N_valid. Range (0, 1]; smaller =
       more extreme. Signed stats (iHS, nSL, Tajima's D, Fay-Wu H, Zeng E)
       are ranked by ``abs(value)``.

Additional columns vary by statistic (e.g., ``h2_h1`` for garud, ``m`` for
lassi, ``mu_var``, ``mu_sfs``, ``mu_ld`` for raisd).


Scan results visualization
---------------------------

From the command line, ``flexsweep scan-plot`` plots scan output files. Two
independent flags choose the figures; with ``--out x.svg``:

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Flags
     - Figures
     - Files
   * - (none)
     - one per statistic, all chromosomes
     - ``x.<col>.svg``
   * - ``--split_chr``
     - one per statistic and chromosome
     - ``x.<col>.<chromosome>.svg``
   * - ``--multi``
     - all statistics stacked, all chromosomes
     - ``x.svg``
   * - ``--multi --split_chr``
     - all statistics stacked, one per chromosome
     - ``x.<chromosome>.svg``

The ``<col>`` and ``<chromosome>`` parts are added only when there is more than one
statistic or chromosome; ``<chromosome>`` is the name in the table (``chr22``,
``SUPER__1``). Chromosomes sharing a figure are separated by dashed
lines; the x-axis shows position in Mb within each chromosome.

.. code-block:: bash

    # iHS and nSL stacked, one figure per chromosome
    flexsweep scan-plot --stat results/YRI.ihs.txt --stat results/YRI.nsl.txt \
        --multi --split_chr --out results/YRI.svg

``--col`` is inferred from the ``{prefix}.{stat}.txt`` file name: the
DAF-standardized ``{rank_col}_std`` column when the file has one (iHS, nSL and the
other DAF-normalized per-SNP statistics), else the statistic's rank column. ``--out`` defaults to ``scan_plot.svg``; a
``.png`` or ``.pdf`` extension selects that format. SVG output keeps text as
editable text and draws points as vectors; a panel with more than 200,000 points
(e.g. genome-wide iHS) embeds its background points as a 300 dpi image to keep the
file small, while outliers, lines and labels stay vector.

All panels and all figures of one call share the same x scale: per-SNP statistics
and window statistics (plotted at window centres, see `Window mode`_) are placed on
one bp axis, so ``yri.ihs.svg`` and ``yri.raisd.svg`` line up. ``--pvalue`` plots
:math:`-\log_{10}(p_{\mathrm{emp}})` and fails if the file has no
``{col}_pvalue`` column.

In Python, ``plot_scan`` from ``flexsweep.utils`` takes the same choices
(``multi``, ``split_chr``) and also draws regional zoom plots, directly from
``scan()`` output or saved TSV files. The examples use ``results`` from the basic scan
in :ref:`the Python API section <scan-python-api>` (ihs, nsl, h12, raisd).

**Genome-wide plot:**

.. code-block:: python

    from flexsweep.utils import plot_scan

    # When passing a scan() dict, stat_cols is resolved automatically:
    # "{rank_col}_std" if the table has it ("ihs" -> "ihs_std"), else the
    # rank column from STAT_REGISTRY ("raisd" -> "mu_total", "lassi" -> "T_m").

    # Single statistic — raw values, top 1% highlighted
    plot_scan({"ihs": results["ihs"]}, out="results/YRI.ihs.svg")

    # Single statistic — empirical p-values (-log10 scale)
    plot_scan({"ihs": results["ihs"]}, pvalue=True, out="results/YRI.ihs.svg")

    # Stacked multi-statistic panels — rank columns resolved automatically
    plot_scan(
        {k: results[k] for k in ["ihs", "h12", "raisd"]},
        pvalue=True,
        multi=True,
        out="results/YRI.multi.svg",
    )
    # Plots: ihs, h12, mu_total (raisd)

    # Several chromosomes: one figure (dashed separators, default) or one per chromosome
    plot_scan({"ihs": results["ihs"]}, split_chr=True, out="results/YRI.ihs.svg")
    # -> results/YRI.ihs.chr1.svg, results/YRI.ihs.chr2.svg, ...

**Regional zoom plot:**

.. code-block:: python

    plot_scan(
        {k: results[k] for k in ["ihs", "raisd"]},
        multi=True,
        chrom="22",
        center=17_000_000,
        window_bp=500_000,
        out="results/YRI.zoom.svg",
    )

**From saved TSV files** (stat_cols must be provided explicitly):

.. code-block:: python

    plot_scan(
        ["results/YRI.ihs.txt", "results/YRI.raisd.txt"],
        stat_cols=["ihs", "mu_total"],   # must match column name in file
        pvalue=True,
        multi=True,
        out="results/YRI.multi.svg",
    )

``plot_scan`` parameters:

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Parameter
     - Default
     - Description
   * - ``stats``
     - required
     - ``dict`` from ``scan()``, a single TSV path, or a list of TSV paths.
   * - ``stat_cols``
     - None
     - Stat column name(s). Required when ``stats`` is a file path / list.
       Defaults to all keys when ``stats`` is a dict.
   * - ``pvalue``
     - False
     - If True, plot :math:`-\log_{10}(p_{\mathrm{emp}})` with threshold
       lines at p = 0.01 and p = 0.001. If False, plot raw values with
       outliers highlighted.
   * - ``top_pct``
     - 0.01
     - Fraction of loci highlighted per tail in raw mode. Statistics with any
       negative value (e.g. iHS, nSL, Tajima's D, Fay-Wu H) get the upper and
       the lower tail; non-negative statistics only the upper one. Tails are
       computed genome-wide, also in zoom and ``split_chr`` plots.
   * - ``chrom``
     - None
     - Chromosome for zoom mode. Provide together with ``center``.
   * - ``center``
     - None
     - Centre position (bp) for zoom mode.
   * - ``window_bp``
     - 500000
     - Half-window in bp for zoom mode (±500 kb around ``center``).
   * - ``multi``
     - False
     - Stack all statistics in one figure. False gives one figure per
       statistic, saved as ``{stem}.<col>{ext}``.
   * - ``split_chr``
     - False
     - One figure per chromosome, saved as ``{stem}.<chromosome>{ext}``. By default all
       chromosomes share one figure, separated by dashed vertical lines, with
       Mb ticks within each chromosome.
   * - ``out``
     - None
     - Save path. SVG by default (a path without extension gets ``.svg``);
       ``.png``/``.pdf`` select that format. If None, shows interactively.
   * - ``figsize``
     - None
     - Figure size tuple. Defaults to (14, 4) genome-wide, (10, 2.5×n) zoom.
   * - ``sharey``
     - False
     - Share y-axis across stacked panels.
   * - ``threshold_lines``
     - None
     - List of ``(y_value, linestyle, label)`` for horizontal lines in
       p-value mode. Pass ``[]`` to suppress defaults.


References
----------

**iHS**
  Voight, B.F., Kudaravalli, S., Wen, X. and Pritchard, J.K. (2006) A map of recent
  positive selection in the human genome. *PLOS Biology*, 4, e72.

**nSL**
  Ferrer-Admetlla, A., Liang, M., Korneliussen, T. and Nielsen, R. (2014) On detecting
  incomplete soft or hard selective sweeps using haplotype structure. *Molecular Biology
  and Evolution*, 31, 1275–1286.

**iSAFE**
  Akbari, A., Vitti, J.J., Iranmehr, A., Bakhtiari, M., Sabeti, P.C., Mirarab, S. and
  Bafna, V. (2018) Identifying the favored mutation in a positive selective sweep.
  *Nature Methods*, 15, 183–185.

**DIND**
  Barreiro, L.B., Henriques, R., Soares, M.J., Oliveira, J., Gasche, C., … and
  Quintana-Murci, L. (2009) Evolutionary dynamics of human Toll-like receptors and their
  different contributions to host defense. *PLOS Genetics*, 5, e1000562.

**HapDAF-s/o, s_ratio, high_freq, low_freq**
  Lauterbur, M.E., Munch, K. and Enard, D. (2023) Versatile detection of diverse selective
  sweeps with Flex-sweep. *Molecular Biology and Evolution*, 40, msad139.

**H12, H2/H1**
  Garud, N.R., Messer, P.W., Buzbas, E.O. and Petrov, D.A. (2015) Recent selective sweeps
  in North American *Drosophila melanogaster* show signatures of soft sweeps. *PLOS
  Genetics*, 11, e1005004.

**h-scan**
  Messer, P.W. h-scan: a program for detecting selective sweeps from patterns of
  homozygosity tract lengths. https://messerlab.org/resources/

  Schlamp, F., van der Made, J., Stambler, R., Chesebrough, L., Boyko, A.R. and
  Messer, P.W. (2016) Evaluating the performance of selection scans to detect
  selective sweeps in domestic dogs. *Molecular Ecology*, 25, 342-356.

**LASSI**
  Harris, A. and DeGiorgio. (2020) A Likelihood Approach for Uncovering Selective Sweep Signatures from haplotype Data

**RAiSD**
  Alachiotis, N. and Pavlidis, P. (2018) RAiSD detects positive selection based on multiple
  signatures of a selective sweep and SNP vectors. *Communications Biology*, 1, 79.

**ω (omega)**
  Kim, Y. and Nielsen, R. (2004) Linkage disequilibrium as a signature of selective sweeps.
  *Genetics*, 167, 1513–1524.

**ZnS**
  Kelly, J.K. (1997) A test of neutrality based on interlocus associations. *Genetics*,
  146, 1197–1206.

**Tajima's D**
  Tajima, F. (1989) Statistical method for testing the neutral mutation hypothesis by DNA
  polymorphism. *Genetics*, 123, 585–595.

**Fay-Wu H**
  Fay, J.C. and Wu, C.I. (2000) Hitchhiking under positive Darwinian selection. *Genetics*,
  155, 1405–1413.

**Zeng E**
  Zeng, K., Fu, Y.X., Shi, S. and Wu, C.I. (2006) Statistical tests for detecting positive
  selection by utilizing high-frequency variants. *Genetics*, 174, 1431–1439.

**Fu-Li D, F**
  Fu, Y.X. and Li, W.H. (1993) Statistical tests of neutrality of mutations. *Genetics*,
  133, 693–709.

**Beta (balancing selection)**
  Siewert, K.M. and Voight, B.F. (2020) BetaScan2: Standardized statistics to detect
  balancing selection utilizing substitution data. *Genome Biology and Evolution*, 12, evaa013.

**NCD1**
  Bitarello, B.D., de Filippo, C., Teixeira, J.C., Schmidt, J.M., Kleinert, P., Meyer, D.
  and Andrés, A.M. (2018) Signatures of long-term balancing selection in human genomes.
  *The American Journal of Human Genetics*, 102, 725–742.

**Outlier approach**
  Akey, J.M. (2009) Constructing genomic maps of positive selection in humans: where do
  we go from here? *Genome Research*, 19, 711–722.

