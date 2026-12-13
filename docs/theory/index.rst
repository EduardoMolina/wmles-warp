Theory manual
=============

The equations the solver discretizes, the schemes it uses and the algorithms that solve them, in the
notation of the code. Every section names the source it describes. Constants of the turbulence model are read
from the code, and links to functions are checked when the manual is built.

.. toctree::
   :maxdepth: 2
   :numbered: 1

   governing_equations
   finite_volume
   inviscid_flux
   viscous_sgs
   wall_models
   boundary_conditions
   spalart_allmaras
   implicit_solver
   unsteady
   structures
   lfd_flutter
   overset

.. toctree::
   :maxdepth: 1

   references

Notation
--------

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Symbol
     - Meaning
   * - :math:`\vc U`, :math:`\vc W`
     - conservative state :math:`[\rho, \rho\vc u, \rho E]` and primitive state :math:`[\rho, \vc u, p]`
   * - :math:`\vc S_f`, :math:`V`
     - area vector of a face (normal × area) and volume of a cell
   * - :math:`\vc R`
     - residual, :math:`V\,\dd\vc U/\dd t`
   * - :math:`\Delta\tau`, :math:`\Delta t`
     - pseudo-time step of the implicit iteration and physical time step
   * - :math:`\mu_t`, :math:`\nut`
     - eddy viscosity (SGS or RANS) and the Spalart–Allmaras working variable
   * - :math:`(\cdot)_L, (\cdot)_R`
     - values on the low-index and high-index side of a face
   * - :math:`\bar{(\cdot)}`
     - arithmetic average over a face
