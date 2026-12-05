
Installation
============

Flex-sweep is a Python package with a command line interface (CLI). It requires
Python ``>=3.12,<3.13``; install it into a virtual environment so that the pinned
dependencies (NumPy 1.26, TensorFlow 2.18) do not clash with other projects. See
:ref:`requirements` for the hardware used in this documentation.

No external simulator is needed. The wheel ships a precompiled
`discoal <https://github.com/kr-colab/discoal>`_ binary for x86-64 Linux. On other
platforms (macOS, ARM), or if that binary cannot run, Flex-sweep clones discoal and
compiles it with ``make`` the first time you simulate; this needs ``git``, ``make``
and a C compiler. See :doc:`simulation` for the lookup order and for using your own
binary.

pip
---

.. code-block:: bash

    pip install flexsweep

On some systems you will need to use ``python3 -m pip`` rather than ``pip``.
This installs the package into your local user Python packages; if the
``flexsweep`` command is not found afterwards, the Python scripts directory is
not on your ``PATH``.

uv
--

`uv <https://docs.astral.sh/uv/>`_ resolves and installs the dependency tree
considerably faster than pip, and can manage the virtual environment for you:

.. code-block:: bash

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install flexsweep

To install the CLI as a standalone tool, without adding Flex-sweep to a
project environment:

.. code-block:: bash

    uv tool install flexsweep

Building from source
--------------------

Building from source is only necessary to run an unreleased revision, or to
build for a platform without a published wheel. The published wheels already
contain the compiled extension described below.

Flex-sweep ships the ancestral-state polarization module
(``flexsweep.polarize``) as a compiled Rust extension, refactored and extended
from `est-sfs <https://doi.org/10.1534/genetics.118.301120>`_. The Rust sources
are bound to Python with `maturin <https://www.maturin.rs/>`_, which is
resolved automatically as a build dependency. The Rust toolchain itself is not,
so a source build additionally requires ``cargo`` and ``rustc``.

Rust links through the system C toolchain, so a source build also needs a C
compiler and linker (``cc``), plus ``curl`` and ``git`` to fetch the installers
and the repository. Minimal systems and container images (for example the
``ubuntu`` or ``debian`` Docker images) ship none of them. Without ``cc`` the
build fails with ``failed to find tool "cc"`` or ``no default linker (cc) was
found in your PATH``. Install them first:

.. code-block:: bash

    # Debian / Ubuntu
    sudo apt-get update
    sudo apt-get install -y build-essential curl git ca-certificates

    # Fedora / RHEL
    sudo dnf install -y gcc gcc-c++ make curl git

    # macOS (Apple command line tools: clang, make, git)
    xcode-select --install

Inside a container you are usually root: drop ``sudo``. The same compiler also
covers the discoal fallback build described above.

Then install the Rust toolchain and uv:

.. code-block:: bash

    # Rust toolchain (skip if `cargo --version` already works)
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    . "$HOME/.cargo/env"    # put cargo on the PATH of the current shell

    # uv (skip if `uv --version` already works)
    curl -LsSf https://astral.sh/uv/install.sh | sh

``rustup`` adds ``cargo`` to the ``PATH`` of new shells only. Source
``$HOME/.cargo/env`` as shown, or open a new terminal, before building.

The same prerequisites apply to ``pip install flexsweep`` on platforms without a
published wheel (for example macOS or ARM), because pip then builds from the
sdist. Only x86-64 Linux is tested.

Clone the repository and build the wheel:

.. code-block:: bash

    git clone https://github.com/jmurga/flexsweep.git
    cd flexsweep
    uv build

``uv build`` compiles the Rust extension and writes both a wheel and an sdist
to ``dist/``. Install the wheel into the environment of your choice:

.. code-block:: bash

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install dist/flexsweep-*.whl

The same wheel can be installed with pip if you prefer:

.. code-block:: bash

    pip install dist/flexsweep-*.whl

.. note::

   ``uv build`` tags the wheel for the glibc of the machine that built it, which
   is what a local installation needs. Wheels meant for redistribution must
   carry a ``manylinux`` tag instead, and therefore must be linked against an
   older glibc than the build host provides. Flex-sweep does this with
   `ziglang <https://pypi.org/project/ziglang/>`_, a package that vendors the
   Zig compiler and is declared as a build dependency, so it is resolved
   automatically rather than installed by hand; ``cargo`` still compiles the
   extension and Zig only acts as the cross-linker. The published wheel and sdist
   are built from a clean clone with:

   .. code-block:: bash

       uvx --with ziglang maturin@1.16.0 build --release --zig --sdist \
           -i python3.12 --out dist

   ``uv build`` ignores the ``manylinux_2_28`` target set under ``[tool.maturin]``
   in ``pyproject.toml``, and maturin applies ``--zig`` only from the command line,
   so redistributable wheels must be built by calling maturin directly. Older maturin
   releases leave ``LICENSE`` out of the sdist, which PyPI rejects.

Testing the installation
------------------------

You can easily test flexsweep by running the CLI in your terminal

.. code-block:: bash

    flexsweep --help

.. code-block:: console

    Usage: flexsweep [OPTIONS] COMMAND [ARGS]...

      CLI for Simulator and CNN.

    Options:
      --help  Show this message and exit.

    Commands:
      cnn                 Run the Flex-sweep CNN for training or prediction.
      dann                Run the Flex-sweep DANN for training or prediction.
      enrichment          Gene-set sweep enrichment and FDR analysis.
      enrichment-plot     Plot enrichment curves from a finished enrichment...
      example             Run the full example on 50 YRI: data, simulations,...
      fvs-discoal         Estimate summary statistics from discoal...
      fvs-vcf             Estimate summary statistics from VCF files and...
      polarize            Polarize VCF using rust est-sfs refactor.
      rank                Rank genomic features by their maximum nearby sweep...
      recombination-bins  Output recombination bins from empirical...
      scan                Standalone outlier scan from a directory of...
      scan-plot           Visualize outlier scan results.
      simulator           Simulate neutral and sweep replicates with discoal.
      split-maf           Split a MAF by reference contig and sort it by...

You can also try to import the package into your python enviroment

.. code-block:: bash

    python -c "import flexsweep"

Start with :doc:`quickstart` for a complete run on a small dataset, then
:doc:`basic_usage` for the full workflow. Each command has its own page:
:doc:`simulation`, :doc:`feature_vectors`, :doc:`cnn`, :doc:`dann`, :doc:`scan`,
:doc:`prediction`, :doc:`enrichment` and :doc:`polarize`.
