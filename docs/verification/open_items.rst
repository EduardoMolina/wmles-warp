Open items
==========

Known gaps, so that nobody takes the results for more than they are.

Unexplained differences
-----------------------

* **TMR bump**: skin friction upstream and downstream of the crest converges to values about 0.5 % below CFL3D and FUN3D. Neither the limiter nor the grid is the
  cause.
* **Supersonic duct**: near the wall centre FUN3D's skin friction dips and this solver's does not. To be repeated on the 481 grid.
* **Roe operator at Mach 3.9**: diverges; only a workaround exists.
* **Slow convergence at wake cuts**: on the CT6 grid the remaining residual is in the very thin cells on both sides of a block interface. Lines that continue across
  the interface should remove it.

Not validated yet
-----------------

* Wall models with pressure gradient, separation or heat transfer. The A-airfoil near stall is set up, its production run is pending.
* Unsteady RANS of shock buffet. The OAT15A case is set up, the runs are open.
* Static aeroelastic CRM. All parts are verified; the coupled solution against the reference is open.
* Flutter of the CRM and the BSCW wing. The BSCW grid is missing.
* LFD against experiment at a shock: for the NACA 64A010 case AGARD CT6 the pressure harmonic follows the data away from the shock, but the linear peaks at the shock
  are 3.5 to 5.5 times the measured ones. The likely cause is the finite amplitude of the experiment (1.01°). A forced-motion URANS at that amplitude has to confirm it.

Measurements still to do
------------------------

* Taylor–Green vortex on 128³ cells, converged statistics at Re\ :sub:`τ` = 180, a supersonic isothermal channel.
* Multi-GPU throughput and scaling on the production node; ``gpu_check.py`` there.
* Iteration counts of multigrid against grid level on all TMR cases.

Not started
-----------

DDES, discrete adjoint and overset grids: stages R7, R9 and R10 of the :doc:`roadmap </developer/roadmap_rans>`.
