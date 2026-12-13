LES and wall-modeled LES
========================

``solver.mode: les`` is the default: explicit time stepping with a low-dissipation flux.

.. code-block:: yaml

   numerics: {precision: float32, flux: keep_pe, sensor: ducros_pressure, dissipation: roe, cfl: 0.8}
   sgs: {model: vreman}
   wall_model:
     type: equilibrium_ode
     exchange: {cell_index: 4}
   boundaries:
     - {faces: [jmin, jmax], type: wall_modeled, thermal: isothermal, T_wall: 1.0}
     - {faces: [imin, imax, kmin, kmax], type: farfield}
   run:
     steps: 200000
     stats_start: 50000
     stats_every: 5
     output_every: 20000
     restart_every: 20000

Wall model
----------

Place the exchange point at about 10 % of the boundary-layer thickness. In the Re\ :sub:`τ` = 5200 channel the error of the
friction velocity drops from −16 % with the first cell to below 1.5 % with cells 4 and 5:

.. live-chart:: exchange

On grids with a varying first-cell height, :cfg:`wall_model.exchange.distance` selects the first cell above a fixed height instead of a fixed cell.
``equilibrium_ode`` is more accurate than ``algebraic`` in every comparison so far.

The model assumes a turbulent boundary layer in equilibrium. Expect errors in laminar leading-edge regions and at separation.

Wall-resolved LES uses ``wall`` faces, ``wall_model: {type: none}`` and a grid with y⁺ ≈ 1.

Shocks
------

Keep the default :cfg:`numerics.sensor` ``ducros_pressure``. The plain ``ducros`` sensor adds dissipation in smooth irrotational
flow and reduces the order of accuracy there.

Driving a channel
-----------------

.. code-block:: yaml

   forcing: {type: constant_mass_flux, direction: [1.0, 0.0, 0.0], target: 1.0}
   init: {type: channel, center: 0.0, half_height: 1.0, amplitude: 0.1}

The forcing history in ``stats.npz`` gives the mean wall shear independently of the wall samples.

Statistics
----------

Averages start at :cfg:`run.stats_start` (a step) or :cfg:`run.stats_start_time` (a time) and are sampled every
:cfg:`run.stats_every` steps. They are stored in restart files, so a long average can be split over several jobs.

.. code-block:: bash

   python verification/channel_profiles.py cases/channel/out/stats.npz --reynolds 125000 --mach 0.2 \
       --utau forcing --lm cases/channel/LM_Channel_5200_mean_prof.dat --plot

Precision
---------

Use ``float32`` for production on GPUs; statistics are accumulated in float64 in any case. The channel gives the same friction
velocity in both precisions within 0.3 points.
