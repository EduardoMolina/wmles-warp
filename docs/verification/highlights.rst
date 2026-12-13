Key results
===========

A selection with short readings. The full tables are in :doc:`results`.

Taylor–Green vortex
-------------------

.. live-chart:: tgv

The transition of the Re = 1600 vortex tests how much the scheme dissipates. On 64³ cells all runs peak about 15 % below the DNS
:cite:p:`vanrees2011` and one time unit early. The run without SGS model is closest, because Vreman and WALE already act during
the laminar phase. A second-order scheme needs about 128³ cells here.

Shock tubes
-----------

.. image:: ../../verification/results/shock_tube_sod_200.png
   :alt: Sod shock tube, computed and exact profiles

.. image:: ../../verification/results/shock_tube_strong_200.png
   :alt: Shock tube with pressure ratio 1000, computed and exact profiles

Sod problem (top) and pressure ratio 1000 (bottom) on 200 cells. The sensor-controlled dissipation captures both without changing parameters. Small
oscillations remain at contact discontinuities, which the sensor sees only through the density.

Channel flow at Re\ :sub:`τ` = 5200
-----------------------------------

.. live-chart:: exchange

The equilibrium model reaches the DNS friction velocity :cite:p:`lee2015` when its exchange point is at about 0.1 δ. The log-layer mismatch
below that height is an error of the LES in its first cells, not of the model: with DNS velocities as input, the model is within
1.6 % at any height up to 0.3 δ.

.. image:: ../../verification/results/channel_re5200_wm_compare_ar2.png
   :alt: Mean velocity and stress profiles of the channel with both wall models against DNS

Mean profiles with both wall models on the coarsest grid, exchange at cell 3.

Flat plate with Spalart–Allmaras
--------------------------------

.. live-chart:: flatplate

All three codes converge to the same skin friction. This solver follows CFL3D on every grid, as expected from the same first-order
convection of :math:`\nut` and the same κ-scheme.

Corner flow in a supersonic duct
--------------------------------

Linear model (SA):

.. image:: ../../verification/results/sa_duct_241_sa.png
   :alt: Duct profiles with the linear model against FUN3D and experiment

With SA-QCR2000:

.. image:: ../../verification/results/sa_duct_241_sa-qcr2000.png
   :alt: Duct profiles with QCR2000 against FUN3D and experiment

The linear model has no corner vortices and misses the diagonal velocity profile. QCR2000 brings it onto FUN3D and the experiment.

Time accuracy
-------------

.. live-chart:: temporal

The error against RK3 on the same grid isolates the time integration: first order for BDF1, second order for BDF2.

Linearized frequency domain
---------------------------

.. live-chart:: lfd-sweep

Theodorsen's theory :cite:p:`theodorsen1935` is inviscid, incompressible and for a flat plate, so it shows the trend and is no reference value.
The quantitative check is against small-amplitude URANS of the same residual: lift and moment agree to 5e-4 at Mach 0.8 with a shock.

.. figure:: ../../verification/results/lfd_naca64a010_ct6.png

   NACA 64A010 pitching at Mach 0.796 (AGARD CT6): computed pressure against the experiment. The linear solution follows the measured harmonic away from the shock. At
   the shock its peaks are 3.5 to 5.5 times the data. At the 1.01° of the experiment the shock is estimated to move several times the width of the peak, so a linear solution
   is not expected to hold there. A URANS at that amplitude is still open.
