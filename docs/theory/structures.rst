Structural model and static aeroelasticity
==========================================

Beam model
----------

The structure is a linear space frame read from a NASTRAN bulk data file: CBEAM elements, CONM2 masses, RBE2 rigid
links and SPC constraints. Each element has the 12×12 stiffness matrix of :cite:t:`przemieniecki1968`
with axial stiffness :math:`EA/L`, torsional stiffness :math:`GJ/L` and two bending planes. Transverse shear enters through

.. math::
   :label: shear

   \phi = \frac{12EI}{k_sAG\,L^2},

with :math:`k_s = 1` for :cfg:`aeroelastic.shear` ``bdf`` (NASTRAN's default) and :math:`\phi = 0` for ``none``
(Euler–Bernoulli). Rigid offsets and RBE2 links are eliminated with :math:`\vc u = \vc G\vc u_a`. The solver provides

.. math::
   :label: beam

   \vc K\vc u = \vc f,\qquad \vc K\vc\phi = \omega_s^2\vc M\vc\phi .

Source: :src:`structure/beam.py:BeamModel`, :src:`structure/bdf.py`.

.. _theory-transfer:

Transfer between beam and surface
---------------------------------

A surface point :math:`\vc p` belongs to the beam station with the same span coordinate. One linear operator :math:`\vc H` gives
its displacement:

.. math::
   :label: transfer

   \vc u_p = \vc u_b(\xi) + \vc\theta(\xi)\times(\vc p - \vc x_b(\xi)),

with :math:`\vc u_b` linear along the beam and cubic (Hermite) across it, and the section rotation consistent with the
slope of the deflected axis. The loads use the transpose, :math:`\vc f = \vc H^T\vc F`. Since :math:`\vc H` reproduces rigid
motions exactly, the transfer conserves total force, total moment and virtual work.

The wall displacement is multiplied by a smooth ramp that goes from zero at the wing–fuselage junction to one over
:cfg:`deform.ramp` × semispan. Source: :src:`structure/transfer.py`, :src:`aeroelastic.py:WingDeformation`.

.. _theory-idw:

Mesh deformation
----------------

Volume nodes take the inverse-distance-weighted average of the boundary displacements :cite:p:`luke2012`:

.. math::
   :label: idw

   \vc d(\vc x) = \frac{\sum_i w_i\vc d_i}{\sum_i w_i},\qquad
   w_i = A_i\Big[\Big(\frac{L}{r_i}\Big)^a + \Big(\frac{\alpha L}{r_i}\Big)^b\Big],\qquad r_i = |\vc x - \vc x_i|,

with :math:`A_i` the boundary area of node :math:`i` and :math:`L` the size of the moving surface. The defaults are
:math:`a = 3`, :math:`b = 5`, :math:`\alpha = 0.2` (:cfg:`deform.idw`). Moving walls take their exact displacement, fixed walls
and the far field do not move, and nodes on symmetry planes slide in their plane. The deformation always starts from the jig
grid. Source: :src:`grid/deform.py:MeshDeformer`.

Static coupling
---------------

``aeroelastic:`` finds the shape in equilibrium with its own loads. Each cycle runs
:cfg:`aeroelastic.inner_iterations` flow iterations, transfers the loads, solves the beam and deforms the grid.
A nondimensional force :math:`F^*` becomes a model force

.. math::
   :label: loads

   F = 2\,q_\infty l^2F^* ,

with :math:`q_\infty` = :cfg:`aeroelastic.q_inf` and :math:`l` the structural length of one nondimensional length. Both must be in the
units of the beam model. The displacement is relaxed with Aitken's method :cite:p:`kuttler2008`,

.. math::
   :label: aitken

   \vc u^{m+1} = \vc u^m + \omega_m\vc r^m,\qquad
   \omega_m = -\omega_{m-1}\frac{\vc r^{m-1}\cdot(\vc r^m - \vc r^{m-1})}{|\vc r^m - \vc r^{m-1}|^2}\in[0.05, 1],

where :math:`\vc r^m` is the beam solution minus the current displacement. With :cfg:`aeroelastic.cl_target`, a secant
iteration adjusts the angle of attack at the same time. The cycle ends when the relative displacement change and the lift error are
below their tolerances, and the flow is then converged on the final shape.

Source: :src:`aeroelastic.py:StaticAeroelastic`.
