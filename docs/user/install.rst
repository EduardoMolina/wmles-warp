Installation
============

Requirements
------------

* Python 3.10 or later
* ``warp-lang``, ``numpy``, ``scipy``, ``pyvista``, ``pyyaml``
* ``h5py`` for CGNS/HDF5 grids (CGNS/ADF grids need no extra package)
* ``matplotlib`` for the plots of the verification scripts, ``pytest`` for the tests

Production runs need NVIDIA GPUs with a CUDA build of Warp. Without one, Warp runs on the CPU with the same code, which is
how development and verification are done on macOS.

Set up
------

The package is used from the source tree; it does not have to be installed. With the conda environment ``pyvista``:

.. code-block:: bash

   git clone https://github.com/EduardoMolina/wmles-warp.git
   cd wmles-warp
   conda activate pyvista
   export PYTHONPATH=$PWD/src
   python -m wmles_wrap --help

``pip install -e .`` also works and adds the command ``wmles``.

.. tip::

   ``conda run`` does not stream output. For long runs call the interpreter of the environment directly, and on a Mac put
   ``caffeinate -i`` in front so that the machine does not sleep.

Check the installation
----------------------

.. code-block:: bash

   python -m pytest -q -p no:warnings

The suite takes a few minutes on a CPU. Tests that need downloaded grids are skipped when the grids are missing. On a GPU node, run also

.. code-block:: bash

   python verification/gpu_check.py

which compares the GPU with the CPU, looks for data races, and reports timings and memory.
