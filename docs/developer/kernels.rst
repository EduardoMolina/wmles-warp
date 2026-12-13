Writing Warp kernels
====================

Kernel factories
----------------

Kernels are created by functions that take a :src:`precision.py:Precision` and are cached per precision:

.. code-block:: python

   @kernel_factory
   def my_kernels(prec: Precision):
       scalar, vec3 = prec.scalar, prec.vec3
       third = scalar(1.0 / 3.0)        # constants belong here

       @wp.kernel(module="unique")
       def k_example(a: wp.array3d(dtype=scalar), out: wp.array3d(dtype=scalar)):
           i, j, k = wp.tid()
           out[i, j, k] = third * a[i, j, k]

       return {"example": k_example}

All mean-flow kernels live in :src:`numerics/kernels.py:make_kernels`. The implicit solver uses
:src:`precision.py:MixedPrecision`, which pairs a residual and a solve precision.

Pitfalls
--------

**Fractional literals are float32.** Inside a kernel, ``scalar(2.0 / 3.0)`` is evaluated in float32 and then converted. A float64
kernel silently loses half its digits. Define such constants in the factory, outside the kernel.

**Loop variables need typed initial values.** A variable that changes inside a dynamic loop must not start from a literal or a closure
constant:

.. code-block:: python

   m = int(0)           # not m = 0
   y = scalar(0.0)      # not y = zero

**No postponed annotations.** A module that defines kernels must not use ``from __future__ import annotations``, because Warp cannot
resolve string annotations against the closure.

**Matrices above 4×4 have no** ``wp.inverse``. Use ``block_solve`` and ``block_inverse`` of :src:`numerics/mixed.py:block_kernels`.

**Copies to the host.** ``.numpy()`` on a device array is a transfer on a GPU but only a view on the CPU, so its cost is invisible in CPU
tests. Do not call it on full fields inside a solver loop. A test watches ``wp.array.numpy`` during an iteration.
On a GPU, writing into the result of ``.numpy()`` does not change the array.

**Kernels that overwrite their input.** A kernel must not write an array that an earlier kernel of the same residual has read. This keeps
the residual compatible with reverse-mode differentiation.

Performance
-----------

* One thread should do a small, even amount of work. The line solver spends one thread per line only on the serial substitution;
  the products with neighbours run in a separate kernel with one thread per cell.
* Small launches leave a GPU idle. :src:`parallel/streams.py:launch_concurrent` runs the kernels of several sub-blocks at once on CUDA streams
  when they write disjoint memory.
* Float64 runs at 1/64 of float32 speed on the production GPUs. Read float64 inputs once and convert them at assembly.
* Measure with ``verification/gpu_check.py``, which times each piece of an iteration.
