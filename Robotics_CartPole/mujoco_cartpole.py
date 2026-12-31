"""MuJoCo physics plant and studio visualization spec for the 4D Cart-Pendulum.

Optional visualization & physics-in-the-loop backend (requires ``uv sync --extra viz``).
Core ``kot_jax`` remains 100% pure-JAX with zero ``mujoco`` dependency.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import mujoco

from kot_jax.cartpole import CartPoleParams

POLE_COLORS_RGBA: dict[str, list[float]] = {
    "Linear": [0.00, 0.45, 0.74, 1.0],
    "Bilinear": [0.00, 0.62, 0.22, 1.0],
    "GeKo": [0.86, 0.12, 0.12, 1.0],
    "KCF": [0.78, 0.04, 0.78, 1.0],
}


def build_cartpole_spec(
    params: CartPoleParams | None = None,
    *,
    accent_rgba: list[float] | None = None,
    rail_half_len: float = 2.4,
    timestep: float = 0.002,
    offwidth: int = 960,
    offheight: int = 540,
) -> mujoco.MjSpec:
    """Build a studio-lit MuJoCo ``MjSpec`` whose physics exactly match ``CartPoleParams``.

    Physics invariants:
    - ``cart`` mass = ``params.M``, slide joint axis ``[1, 0, 0]``, damping = ``params.bx``
    - ``pole`` ``ipos = [0, 0, params.l]``, mass = ``params.m``,
      inertia = ``[params.I, params.I, 1e-4]``, hinge joint axis ``[0, 1, 0]``,
      damping = ``params.bth``
    - Motor actuator ``force`` on ``slider`` with gear ``1``
    """
    p = params if params is not None else CartPoleParams()
    pole_col = accent_rgba if accent_rgba is not None else [0.78, 0.04, 0.78, 1.0]

    spec = mujoco.MjSpec()
    spec.modelname = "koopman_cartpole"
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.option.gravity = [0.0, 0.0, -p.g]

    # Single <visual> block rule
    spec.visual.global_.offwidth = offwidth
    spec.visual.global_.offheight = offheight
    spec.visual.headlight.ambient = [0.36, 0.38, 0.44]
    spec.visual.headlight.diffuse = [0.68, 0.70, 0.74]
    spec.visual.headlight.specular = [0.38, 0.38, 0.42]
    spec.visual.rgba.haze = [0.06, 0.08, 0.12, 1.0]
    spec.visual.map.znear = 0.05
    spec.visual.map.zfar = 25.0

    # Checkerboard studio floor
    spec.add_texture(
        name="cp_floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.10, 0.12, 0.16],
        rgb2=[0.14, 0.17, 0.22],
        width=256,
        height=256,
    )
    floor_mat = spec.add_material(name="cp_floor_mat", reflectance=0.12, shininess=0.35, specular=0.30)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "cp_floor_tex"
    floor_mat.texrepeat = [10, 10]
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[8.0, 8.0, 0.1],
        material="cp_floor_mat",
        contype=0,
        conaffinity=0,
    )

    spec.worldbody.add_light(
        name="key_light",
        pos=[1.4, -3.6, 3.8],
        dir=[-0.25, 0.70, -0.68],
        diffuse=[0.95, 0.96, 1.0],
        specular=[0.5, 0.5, 0.55],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[-2.6, -2.0, 2.4],
        dir=[0.6, 0.5, -0.5],
        diffuse=[0.32, 0.40, 0.54],
        specular=[0.12, 0.16, 0.22],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        castshadow=False,
    )

    # Metallic rail, cross-ties, end stops, and origin target line
    rail_z = 0.42
    rail_body = spec.worldbody.add_body(name="rail_structure")
    for ry in (-0.08, 0.08):
        rail_body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-rail_half_len, ry, rail_z, rail_half_len, ry, rail_z],
            size=[0.022],
            rgba=[0.62, 0.66, 0.74, 1.0],
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
        )
    for sx in (-rail_half_len, rail_half_len):
        rail_body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sx, 0.0, rail_z + 0.03],
            size=[0.05, 0.16, 0.11],
            rgba=[0.30, 0.34, 0.42, 1.0],
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
        )
        rail_body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            fromto=[sx, 0.0, 0.0, sx, 0.0, rail_z],
            size=[0.035],
            rgba=[0.24, 0.28, 0.35, 1.0],
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
        )
    # Center origin marker pillar & gold upright guide tick
    rail_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.02],
        size=[0.08, 0.24, 0.02],
        rgba=[0.95, 0.76, 0.16, 0.85],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    rail_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.04, rail_z + 0.14, 0.0, 0.04, rail_z + 1.18],
        size=[0.008],
        rgba=[0.95, 0.76, 0.16, 0.38],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )

    # Articulated Cart (exact physical mass & damping)
    cart = spec.worldbody.add_body(name="cart", pos=[0.0, 0.0, rail_z])
    cart.mass = p.M
    cart.inertia = [0.01, 0.01, 0.01]
    cart.add_joint(
        name="slider",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1.0, 0.0, 0.0],
        damping=p.bx,
    )
    # Cart chassis (visual-only so mass stays strictly params.M)
    cart.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.02],
        size=[0.18, 0.12, 0.075],
        rgba=[0.22, 0.26, 0.33, 1.0],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    cart.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.122, 0.02],
        size=[0.16, 0.008, 0.032],
        rgba=pole_col,
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    # Four wheel discs
    for wx in (-0.12, 0.12):
        for wy in (-0.11, 0.11):
            cart.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                fromto=[wx, wy - 0.018, -0.052, wx, wy + 0.018, -0.052],
                size=[0.038],
                rgba=[0.55, 0.60, 0.68, 1.0],
                contype=0,
                conaffinity=0,
                group=1,
                mass=0,
            )
    # Pivot axle hub
    cart.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        fromto=[0.0, -0.08, 0.08, 0.0, 0.08, 0.08],
        size=[0.038],
        rgba=[0.82, 0.85, 0.90, 1.0],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )

    # Articulated Pendulum Pole (exact physical mass, CoM, inertia & damping)
    pole = cart.add_body(name="pole", pos=[0.0, 0.0, 0.08])
    pole.ipos = [0.0, 0.0, p.l]
    pole.mass = p.m
    pole.inertia = [p.I, p.I, 1e-4]
    pole.add_joint(
        name="hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        damping=p.bth,
    )
    full_len = 2.0 * p.l
    pole.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, full_len],
        size=[0.030],
        rgba=pole_col,
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    pole.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, full_len],
        size=[0.068],
        rgba=[
            min(1.0, pole_col[0] + 0.16),
            min(1.0, pole_col[1] + 0.16),
            min(1.0, pole_col[2] + 0.16),
            1.0,
        ],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )

    # Live mocap force arrow on cart
    shaft = spec.worldbody.add_body(name="force_shaft", mocap=True, pos=[0.0, -0.16, rail_z + 0.02])
    shaft.add_geom(
        name="force_shaft_geom",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.4, 0.0, 0.0],
        size=[0.022],
        rgba=[1.0, 0.55, 0.18, 0.95],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    head = spec.worldbody.add_body(name="force_head", mocap=True, pos=[0.0, -0.16, rail_z + 0.02])
    head.add_geom(
        name="force_head_up",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, -0.09, 0.0, 0.055],
        size=[0.018],
        rgba=[1.0, 0.55, 0.18, 0.98],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    head.add_geom(
        name="force_head_dn",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, -0.09, 0.0, -0.055],
        size=[0.018],
        rgba=[1.0, 0.55, 0.18, 0.98],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )

    # Impulse disturbance flash ring (mocap)
    flash = spec.worldbody.add_body(name="impulse_flash", mocap=True, pos=[0.0, -0.12, -3.0])
    n_ring = 14
    rr = 0.16
    for i in range(n_ring):
        a0 = 2.0 * math.pi * i / n_ring
        a1 = 2.0 * math.pi * (i + 1) / n_ring
        flash.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[rr * math.cos(a0), 0.0, rr * math.sin(a0), rr * math.cos(a1), 0.0, rr * math.sin(a1)],
            size=[0.014],
            rgba=[1.0, 0.92, 0.25, 0.95],
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
        )

    act = spec.add_actuator(
        name="force",
        target="slider",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    act.set_to_motor()
    return spec


def update_cartpole_visual_overlays(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    cart_x: float,
    theta: float,
    u_phys: float,
    u_max: float = 35.0,
    impulse_active: bool = False,
    pole_len: float = 1.0,
) -> None:
    """Update live force arrow and impulse flash halo mocap poses before rendering."""
    shaft_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "force_shaft")
    head_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "force_head")
    flash_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "impulse_flash")
    shaft_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "force_shaft_geom")
    head_u_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "force_head_up")
    head_d_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "force_head_dn")

    s_mid = int(model.body_mocapid[shaft_bid])
    h_mid = int(model.body_mocapid[head_bid])
    f_mid = int(model.body_mocapid[flash_bid])

    rail_z = 0.44
    if abs(u_phys) > 0.35:
        sgn = 1.0 if u_phys > 0.0 else -1.0
        frac = min(abs(u_phys) / u_max, 1.0)
        arrow_len = 0.14 + 0.48 * frac
        start_x = cart_x + sgn * 0.21
        tip_x = start_x + sgn * arrow_len
        model.geom_pos[shaft_gid] = [0.0, 0.0, 0.0]
        model.geom_size[shaft_gid, 1] = 0.5 * arrow_len
        data.mocap_pos[s_mid] = [0.5 * (start_x + tip_x), -0.16, rail_z]
        data.mocap_pos[h_mid] = [tip_x, -0.16, rail_z]
        quat = [1.0, 0.0, 0.0, 0.0] if sgn > 0.0 else [0.0, 0.0, 0.0, 1.0]
        data.mocap_quat[s_mid] = quat
        data.mocap_quat[h_mid] = quat
        rgba = [0.35 + 0.65 * frac, 0.85 - 0.50 * frac, 0.92 - 0.78 * frac, 0.96]
        model.geom_rgba[shaft_gid] = rgba
        model.geom_rgba[head_u_gid] = rgba
        model.geom_rgba[head_d_gid] = rgba
    else:
        data.mocap_pos[s_mid] = [0.0, -0.16, -3.0]
        data.mocap_pos[h_mid] = [0.0, -0.16, -3.0]

    if impulse_active:
        tip_x = cart_x + pole_len * math.sin(theta)
        tip_z = 0.50 + pole_len * math.cos(theta)
        data.mocap_pos[f_mid] = [tip_x, -0.06, tip_z]
    else:
        data.mocap_pos[f_mid] = [0.0, -0.12, -3.0]


class MuJoCoCartPolePlant:
    """Real MuJoCo ``mj_step`` Cart-Pendulum plant matching ``CartPoleParams``."""

    def __init__(
        self,
        params: CartPoleParams | None = None,
        *,
        accent_rgba: list[float] | None = None,
        timestep: float = 0.002,
        offwidth: int = 960,
        offheight: int = 540,
    ) -> None:
        self.params = params if params is not None else CartPoleParams()
        self.timestep = float(timestep)
        self.n_substeps = int(round(self.params.Ts / self.timestep))
        if abs(self.n_substeps * self.timestep - self.params.Ts) > 1e-9:
            raise ValueError(
                f"Ts={self.params.Ts} must be an integer multiple of timestep={self.timestep}."
            )
        self.spec = build_cartpole_spec(
            self.params,
            accent_rgba=accent_rgba,
            timestep=self.timestep,
            offwidth=offwidth,
            offheight=offheight,
        )
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)

    def reset(self, x0) -> jnp.ndarray:
        """Reset cart-pole state to ``x0 = [p, dp, theta, dth]``."""
        p, dp, th, dth = (float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = p
        self.data.qpos[1] = th
        self.data.qvel[0] = dp
        self.data.qvel[1] = dth
        self.data.ctrl[0] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def step(self, u: float) -> jnp.ndarray:
        """Apply ZOH cart force ``u`` [N] and integrate ``n_substeps`` via ``mj_step``."""
        self.data.ctrl[0] = float(u)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.state()

    def apply_impulse(self, d_dth: float) -> jnp.ndarray:
        """Apply an instantaneous angular-velocity kick ``d_dth`` [rad/s] to the pendulum."""
        self.data.qvel[1] = float(self.data.qvel[1]) + float(d_dth)
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def state(self) -> jnp.ndarray:
        """Return current state ``[p, dp, theta, dth]`` as a float64 ``jax.Array``."""
        return jnp.array(
            [
                float(self.data.qpos[0]),
                float(self.data.qvel[0]),
                float(self.data.qpos[1]),
                float(self.data.qvel[1]),
            ],
            dtype=jnp.float64,
        )
