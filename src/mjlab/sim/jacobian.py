"""Jacobian helpers that MuJoCo Warp does not export."""

from __future__ import annotations

import mujoco_warp as mjwarp
import warp as wp

# MuJoCo Warp exports ``jac`` but no Jacobian time derivative; its per-DOF
# building block is private.
from mujoco_warp._src.support import jac_dot_dof


@wp.kernel
def _jac_dot_kernel(
  # Model:
  body_parentid: wp.array[int],
  body_rootid: wp.array[int],
  jnt_type: wp.array[int],
  jnt_dofadr: wp.array[int],
  dof_bodyid: wp.array[int],
  dof_jntid: wp.array[int],
  body_isdofancestor: wp.array2d[int],
  # Data in:
  subtree_com_in: wp.array2d[wp.vec3],
  cdof_in: wp.array2d[wp.spatial_vector],
  cvel_in: wp.array2d[wp.spatial_vector],
  cdof_dot_in: wp.array2d[wp.spatial_vector],
  # In:
  point: wp.array[wp.vec3],
  body: wp.array[int],
  # Out:
  jacp_out: wp.array3d[float],
  jacr_out: wp.array3d[float],
):
  worldid, dofid = wp.tid()
  jacp, jacr = jac_dot_dof(
    body_parentid,
    body_rootid,
    jnt_type,
    jnt_dofadr,
    dof_bodyid,
    dof_jntid,
    body_isdofancestor,
    subtree_com_in,
    cdof_in,
    cvel_in,
    cdof_dot_in,
    point[worldid],
    body[worldid],
    dofid,
    worldid,
  )
  for i in range(3):
    jacp_out[worldid, i, dofid] = jacp[i]
    jacr_out[worldid, i, dofid] = jacr[i]


def jac_dot(
  m: mjwarp.Model,
  d: mjwarp.Data,
  jacp: wp.array3d,
  jacr: wp.array3d,
  point: wp.array,
  body: wp.array,
) -> None:
  """Time derivative of the Jacobian of a body-fixed point, per world.

  The counterpart of ``mujoco_warp.jac`` and of MuJoCo's ``mj_jacDot``. The
  result is the derivative at the current state: it depends on the current
  ``qvel`` (through ``cvel`` and ``cdof_dot``), so velocity-stage kinematics
  must be up to date (``forward()`` or ``step1()``).

  Args:
    m: The model.
    d: The data.
    jacp: Output, translational part, shape (nworld, 3, nv).
    jacr: Output, rotational part, shape (nworld, 3, nv).
    point: World-frame point per world, shape (nworld,) of ``wp.vec3``.
    body: Body the point is fixed to, per world, shape (nworld,) of int.
  """
  wp.launch(
    _jac_dot_kernel,
    dim=(d.nworld, m.nv),
    inputs=[
      m.body_parentid,
      m.body_rootid,
      m.jnt_type,
      m.jnt_dofadr,
      m.dof_bodyid,
      m.dof_jntid,
      m.body_isdofancestor,
      d.subtree_com,
      d.cdof,
      d.cvel,
      d.cdof_dot,
      point,
      body,
    ],
    outputs=[jacp, jacr],
  )
