"""MuJoCo physics plant and studio visualization spec for N-link (Double 6D / Triple 8D) Cart-Pendulum.

Optional visualization & physics-in-the-loop backend (requires ``uv sync --extra viz``).
Core ``kot_jax`` remains 100% pure-JAX with zero ``mujoco`` dependency.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import mujoco

from kot_jax.multi_cartpole import MultiCartPoleParams

POLE_COLORS_RGBA: dict[str, list[float]] = {
    "Linear": [0.00, 0.45, 0.74, 1.0],
    "Bilinear": [0.00, 0.62, 0.22, 1.0],
    "GeKo": [0.86, 0.12, 0.12, 1.0],
    "KCF": [0.78, 0.04, 0.78, 1.0],
}


def build_multi_cartpole_spec(
    params: MultiCartPoleParams,
    *,
    accent_rgba: list[float] | None = None,
    rail_half_len: float = 2.6,
    timestep: float = 0.001,
    offwidth: int = 960,
    offheight: int = 540,
) -> mujoco.MjSpec:
    """Build a studio-lit MuJoCo ``MjSpec`` whose physics match ``MultiCartPoleParams`` 1-to-1."""
    N = params.n_links
    base_col = accent_rgba if accent_rgba is not None else [0.78, 0.04, 0.78, 1.0]
    total_len = sum(params.lengths)

    spec = mujoco.MjSpec()
    spec.modelname = f"koopman_cartpole_{N}link"
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.option.gravity = [0.0, 0.0, -params.g]

    # Single <visual> block rule
    spec.visual.global_.offwidth = offwidth
    spec.visual.global_.offheight = offheight
    spec.visual.headlight.ambient = [0.36, 0.38, 0.44]
    spec.visual.headlight.diffuse = [0.68, 0.70, 0.74]
    spec.visual.headlight.specular = [0.38, 0.38, 0.42]
    spec.visual.rgba.haze = [0.06, 0.08, 0.12, 1.0]
    spec.visual.map.znear = 0.05
    spec.visual.map.zfar = 30.0

    # Checkerboard studio floor
    spec.add_texture(
        name="mcp_floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.10, 0.12, 0.16],
        rgb2=[0.14, 0.17, 0.22],
        width=256,
        height=256,
    )
    floor_mat = spec.add_material(name="mcp_floor_mat", reflectance=0.12, shininess=0.35, specular=0.30)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "mcp_floor_tex"
    floor_mat.texrepeat = [12, 12]
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[10.0, 10.0, 0.1],
        material="mcp_floor_mat",
        contype=0,
        conaffinity=0,
    )

    spec.worldbody.add_light(
        name="key_light",
        pos=[1.6, -4.4, 4.4],
        dir=[-0.22, 0.72, -0.66],
        diffuse=[0.95, 0.96, 1.0],
        specular=[0.5, 0.5, 0.55],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill_light",
        pos=[-3.0, -2.5, 2.8],
        dir=[0.6, 0.5, -0.5],
        diffuse=[0.32, 0.40, 0.54],
        specular=[0.12, 0.16, 0.22],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        castshadow=False,
    )

    # Metallic rail, end stops, origin gold marker & tall upright guide line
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
    rail_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.02],
        size=[0.09, 0.26, 0.02],
        rgba=[0.95, 0.76, 0.16, 0.85],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    rail_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.05, rail_z + 0.14, 0.0, 0.05, rail_z + 0.08 + total_len + 0.25],
        size=[0.008],
        rgba=[0.95, 0.76, 0.16, 0.40],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )

    # Articulated Cart (exact physical mass & damping)
    cart = spec.worldbody.add_body(name="cart", pos=[0.0, 0.0, rail_z])
    cart.mass = params.M
    cart.inertia = [0.01, 0.01, 0.01]
    cart.add_joint(
        name="slider",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1.0, 0.0, 0.0],
        damping=params.bx,
    )
    cart.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.02],
        size=[0.19, 0.12, 0.075],
        rgba=[0.22, 0.26, 0.33, 1.0],
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    cart.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.122, 0.02],
        size=[0.17, 0.008, 0.032],
        rgba=base_col,
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    for wx in (-0.13, 0.13):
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

    # Nested articulated pendulum links (exact mass, CoM, inertia & damping)
    parent = cart
    radii = (0.030, 0.025, 0.020)
    for i in range(N):
        L = params.lengths[i]
        m_i = params.masses[i]
        I_i = m_i * L * L / 12.0
        pos_z = 0.08 if i == 0 else params.lengths[i - 1]
        shade = 0.09 * i
        link_col = [
            min(1.0, base_col[0] + shade),
            min(1.0, base_col[1] + shade),
            min(1.0, base_col[2] + shade),
            1.0,
        ]

        link = parent.add_body(name=f"link{i+1}", pos=[0.0, 0.0, pos_z])
        link.ipos = [0.0, 0.0, 0.5 * L]
        link.mass = m_i
        link.inertia = [I_i, I_i, 1e-5]
        link.add_joint(
            name=f"hinge{i+1}",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            damping=params.bth[i],
        )

        # Metallic hinge elbow hub
        hub_r = 0.042 if i == 0 else (0.036 if i == 1 else 0.030)
        link.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            fromto=[0.0, -0.055, 0.0, 0.0, 0.055, 0.0],
            size=[hub_r],
            rgba=[0.84, 0.87, 0.92, 1.0],
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
        )
        # Tapered link capsule
        link.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.0, 0.0, 0.0, L],
            size=[radii[min(i, len(radii) - 1)]],
            rgba=link_col,
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
        )
        if i == N - 1:
            # Bright tip bob sphere on top link
            link.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[0.0, 0.0, L],
                size=[0.058],
                rgba=[
                    min(1.0, base_col[0] + 0.25),
                    min(1.0, base_col[1] + 0.25),
                    min(1.0, base_col[2] + 0.25),
                    1.0,
                ],
                contype=0,
                conaffinity=0,
                group=1,
                mass=0,
            )
        parent = link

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


def update_multi_cartpole_visual_overlays(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    cart_x: float,
    thetas,
    lengths: tuple[float, ...],
    u_phys: float,
    u_max: float = 75.0,
    impulse_active: bool = False,
    impulse_joint: int = 1,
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
    if abs(u_phys) > 0.5:
        sgn = 1.0 if u_phys > 0.0 else -1.0
        frac = min(abs(u_phys) / u_max, 1.0)
        arrow_len = 0.14 + 0.52 * frac
        start_x = cart_x + sgn * 0.22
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
        # Forward kinematics to the tip of the kicked link (1-indexed joint_idx -> link 0..impulse_joint-1)
        x_fk = cart_x
        z_fk = 0.50
        phi = 0.0
        n_end = max(1, min(int(impulse_joint), len(lengths)))
        for i in range(n_end):
            phi += float(thetas[i])
            x_fk += float(lengths[i]) * math.sin(phi)
            z_fk += float(lengths[i]) * math.cos(phi)
        data.mocap_pos[f_mid] = [x_fk, -0.06, z_fk]
    else:
        data.mocap_pos[f_mid] = [0.0, -0.12, -3.0]


class MuJoCoMultiCartPolePlant:
    """Real MuJoCo ``mj_step`` N-link Cart-Pendulum plant matching ``MultiCartPoleParams``."""

    def __init__(
        self,
        params: MultiCartPoleParams,
        *,
        accent_rgba: list[float] | None = None,
        timestep: float = 0.001,
        offwidth: int = 960,
        offheight: int = 540,
    ) -> None:
        self.params = params
        self.timestep = float(timestep)
        self.n_substeps = int(round(self.params.Ts / self.timestep))
        if abs(self.n_substeps * self.timestep - self.params.Ts) > 1e-9:
            raise ValueError(
                f"Ts={self.params.Ts} must be an integer multiple of timestep={self.timestep}."
            )
        self.spec = build_multi_cartpole_spec(
            self.params,
            accent_rgba=accent_rgba,
            timestep=self.timestep,
            offwidth=offwidth,
            offheight=offheight,
        )
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)

    def reset(self, x0) -> jnp.ndarray:
        """Reset state to ``x0 = [p, dp, theta_1..N, dtheta_1..N]``."""
        N = self.params.n_links
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = float(x0[0])
        self.data.qvel[0] = float(x0[1])
        for i in range(N):
            self.data.qpos[1 + i] = float(x0[2 + i])
            self.data.qvel[1 + i] = float(x0[2 + N + i])
        self.data.ctrl[0] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def step(self, u: float) -> jnp.ndarray:
        """Apply ZOH cart force ``u`` [N] and integrate ``n_substeps`` via ``mj_step``."""
        self.data.ctrl[0] = float(u)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.state()

    def apply_impulse(self, joint_idx: int, d_dth: float) -> jnp.ndarray:
        """Apply an instantaneous angular-velocity kick ``d_dth`` [rad/s] to hinge ``joint_idx`` (1=link1)."""
        self.data.qvel[int(joint_idx)] = float(self.data.qvel[int(joint_idx)]) + float(d_dth)
        mujoco.mj_forward(self.model, self.data)
        return self.state()

    def state(self) -> jnp.ndarray:
        """Return current state ``[p, dp, theta_1..N, dtheta_1..N]`` as float64 ``jax.Array``."""
        N = self.params.n_links
        vals = (
            [float(self.data.qpos[0]), float(self.data.qvel[0])]
            + [float(self.data.qpos[1 + i]) for i in range(N)]
            + [float(self.data.qvel[1 + i]) for i in range(N)]
        )
        return jnp.array(vals, dtype=jnp.float64)
