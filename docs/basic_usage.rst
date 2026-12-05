Basic usage
===========

The examples below use the Yoruba (YRI) population from the 1000 Genomes
Project (n = 108), which is one of the populations with higher sample size and
nucleotide diversity. All timing estimates are based on a 24-core AMD Ryzen 9
PRO 5945 workstation with 64 GB RAM and an NVIDIA RTX 3080.

.. important::

   This page analyses the ``yri_vcfs/`` folder built in :doc:`data_preparation`:
   one phased, polarized and masked VCF per autosome for the 108 unrelated YRI
   (1000GP, GRCh38). Build it first, or follow the same steps for your own data
   (:ref:`vcf-requirements`).

The full workflow (simulations, feature vector estimation for all 22 YRI autosomes,
training and genome-wide prediction) completes in about 2 hours on this
configuration. For a run that finishes in minutes, start with :doc:`quickstart`.

Command line
------------

.. code-block:: bash

    # Simulate 22,000 neutral + 22,000 sweep replicates (~70 min)
    flexsweep simulator \
        --sample_size 216 \
        --demes yri \
        --output_folder yri_test \
        --nthreads 24 \
        --num_simulations 22000 \
        --seed 1

.. code-block:: bash

    # Estimate feature vectors from simulations (~50 min)
    flexsweep fvs-discoal \
        --simulations_path yri_test \
        --nthreads 24

.. code-block:: bash

    # Estimate feature vectors from VCF (~27 min, 22 autosomes)
    flexsweep fvs-vcf \
        --vcf_path yri_vcfs \
        --recombination_map decode \
        --nthreads 24 \
        --suffix yri

.. code-block:: bash

    # Train and predict (~4 min on RTX 3080)
    flexsweep cnn \
        --train_data yri_test/fvs.parquet \
        --predict_data yri_vcfs/fvs_yri.parquet \
        --output_folder yri_test \
        --seed 1


Python interface
----------------

.. code-block:: python

    import flexsweep as fs

    simulator = fs.Simulator(
        216, "yri", "yri_test",
        num_simulations=22000, nthreads=24, seed=1
    )

    # Draw per-replicate parameters (mu, r, s, t, start/end frequencies, discoal seeds)
    df_params = simulator.create_params()

    # Simulate
    sims_list = simulator.simulate()

    # Estimate feature vectors from simulations
    fvs_sims = fs.summary_statistics(data_dir="yri_test", nthreads=24)

    # Estimate feature vectors from VCF
    fvs_vcf = fs.summary_statistics(
        data_dir="yri_vcfs",
        vcf=True,
        nthreads=24,
        recombination_map=fs.DECODE_MAP,
        suffix='yri',
    )

    # Train and predict
    fs_cnn = fs.CNN(
        train_data="yri_test/fvs.parquet",
        predict_data="yri_vcfs/fvs_yri.parquet",
        output_folder="yri_test",
        seed=1,
    )
    fs_cnn.train()
    fs_cnn.predict()

The training incorporates early stopping to prevent overfitting and converges
in about 40 epochs for YRI-sized datasets.

The package ships the demographic models of all 26 1000 Genomes populations,
single-population :math:`N_e(t)` trajectories estimated with
`Relate <https://doi.org/10.1038/s41588-019-0484-x>`_ (``--demes yri``, ``ceu``,
``chb``, ... or ``constant``; see :ref:`shipped-models`), and the
sex-averaged `deCODE recombination map <https://doi.org/10.1126/science.aau1043>`_ on
GRCh38 (``--recombination_map decode``). You can inspect them directly:

.. code-block:: python

    import flexsweep as fs

    # View the YRI demographic model
    print(fs.simulate_discoal.demes.load(fs.DEMES_EXAMPLES['yri']))

    # View the deCODE recombination map
    print(fs.pl.read_csv(
        fs.DECODE_MAP,
        separator="\t",
        comment_prefix="#",
        schema=fs.pl.Schema([
            ("chr", fs.pl.String),
            ("start", fs.pl.Int64),
            ("end", fs.pl.Int64),
            ("cm_mb", fs.pl.Float64),
            ("cm", fs.pl.Float64),
        ])
    ))

``--seed`` makes runs reproducible: the simulator stores per-replicate discoal seeds
in ``params.txt.gz``, and seeded CPU training gives identical predictions. GPU
training is not reproducible because some GPU kernels are non-deterministic, and a
model trained on GPU differs from one trained on CPU with the same seed: on the example
data, 2% of DANN and 0.6% of CNN predicted classes differed. Predicting with a given
model agrees between GPU and CPU to within 1e-3.

In Python, import flexsweep before polars (or before any package that imports
polars). On import, flexsweep limits polars to one thread (``nthreads`` sets the
number of worker processes instead), and polars reads that setting only when it is
first loaded. With polars loaded first,
normalized feature vectors and scan statistics can differ from the CLI output in the
last digits (up to about 1e-14).
