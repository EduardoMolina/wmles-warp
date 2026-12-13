Aeroelastic analysis
====================

Three analyses share the same building blocks: a beam model of the wing, the transfer between beam and surface, and mesh
deformation. The theory is in :doc:`/theory/structures` and :doc:`/theory/lfd_flutter`.

Check the beam model
--------------------

.. code-block:: bash

   python -m wmles_wrap beam cases/crm/equivalent_beam.bdf --modes 10 --shear bdf

prints displacements, natural frequencies and masses, to compare with NASTRAN. Use ``--shear bdf`` to reproduce NASTRAN's shear
flexibility. The reader accepts CBEAM, CONM2, RBE2 and SPC models and stops at cards it does not know.

Prescribed deflection
---------------------

``deform.tables`` applies a known wing shape, such as a measured bending and twist distribution. It can be used in any run or
written to a new grid:

.. code-block:: yaml

   deform:
     axis: {points: [[0.5, 0.0, 0.0], [0.5, 10.0, 0.0]]}   # grid-file units
     span_axis: y
     up_axis: z
     tables:
       eta:   [0.0, 0.5, 1.0]
       w:     [0.0, 0.05, 0.20]      # bending, grid-file units
       theta: [0.0, -0.5, -1.2]      # twist, degrees, nose up positive

.. code-block:: bash

   python -m wmles_wrap deform case.yaml flight.cgns

Static coupling
---------------

.. code-block:: yaml

   solver: {mode: rans}
   sgs: {model: none}
   wall_model: {type: none}
   flow: {lift_axis: z, ref_area: 3.9093}
   numerics: {flux: roe_muscl}
   rans: {turbulence: sa, cfl_max: 200.0}
   deform:
     axis: {bdf: equivalent_beam.bdf, scale: 0.027}   # structure length / grid length
     junction: 120.5                                  # wing root, grid-file units
     blocks: [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
   aeroelastic:
     q_inf: 9.611             # in the units of the beam: lbf/in^2 here
     shear: bdf
     cl_target: 0.5           # optional: adjusts the angle of attack
     initial_iterations: 800
     inner_iterations: 200

.. warning::

   :cfg:`aeroelastic.q_inf` must be in the force and length units of the beam model. A value in lbf/ft² with an inch–lbf beam makes
   the loads 144 times too large. The first cycle logs the beam lift next to :math:`C_Lq_\infty S`; they should agree,
   and a deflection above 10 % of the semispan gives a warning.

``aeroelastic.dat`` records each cycle: angle of attack, forces, tip deflection and twist, relaxation factor and relative change.
``deflection.dat`` has the final shape along the span.

.. _user-lfd:

Generalized forces (LFD)
------------------------

``lfd`` runs after the steady or static aeroelastic solution. It computes the generalized aerodynamic forces for every mode
and reduced frequency:

.. code-block:: yaml

   solver: {mode: rans}
   sgs: {model: none}
   wall_model: {type: none}
   flow: {ref_length: 1.0, ref_area: 1.0, moment_center: [0.25, 0.0, 0.0]}
   numerics: {flux: roe_muscl, entropy_fix_linear: 0.05}
   rans: {turbulence: sa, tolerance: 1.0e-10}
   modes:
     - {type: plunge, frequency: 20.0, mass: 5.0}
     - {type: pitch, frequency: 35.0, mass: 2.0}
   lfd:
     reduced_frequencies: [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
     tolerance: 1.0e-6

* Set :cfg:`numerics.entropy_fix_linear` to 0.05. Without it the flux has a kink and the linearization is not well defined.
* Converge the steady state well: the linearization is about that state.
* With a shock, the result holds for small amplitudes only. The peak at the shock is narrow and high, and a finite motion smears it
  (:doc:`AGARD CT6 </verification/highlights>`).
* ``gafs.dat`` gets one row per solution. An interrupted run continues with the missing ones.
* If GMRES stalls, raise :cfg:`lfd.restart` (memory about 24 bytes × 2 per cell and vector) or lower :cfg:`lfd.cfl`.

Flutter
-------

Flutter is computed from the stored generalized forces in seconds, so the sweep can be repeated with other structural
parameters:

.. code-block:: yaml

   solver: {mode: rans}
   sgs: {model: none}
   wall_model: {type: none}
   numerics: {flux: roe_muscl, entropy_fix_linear: 0.05}
   modes:
     - {type: plunge, frequency: 20.0, mass: 5.0}
     - {type: pitch, frequency: 35.0, mass: 2.0}
   lfd: {reduced_frequencies: [0.0, 0.1, 0.2, 0.4]}
   flutter:
     velocity: 120.0        # structure units
     q_max: 8000.0
     points: 100
     damping: 0.0
     length: 0.4            # structural length of one nondimensional length

.. code-block:: bash

   python -m wmles_wrap flutter case.yaml

prints the flutter and divergence points and writes ``flutter.dat`` with damping and frequency of every mode. Speed and Mach number are
fixed while the dynamic pressure varies.
