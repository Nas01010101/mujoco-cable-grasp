#!/usr/bin/env python3
"""
grasp_demo.py — friction-grasp a composite cable with a parallel-jaw gripper and
lift it under gravity, headless, with numeric verification.

Sequence:
  1. settle   — cable falls and rests on the floor under gravity.
  2. descend  — gripper base lowers so the open jaws straddle a mid-span segment.
  3. close    — jaws close with a controlled position target (controlled force).
  4. dwell    — hold closed to establish the grasp.
  5. lift     — raise the gripper base slowly.
  6. hold     — keep lifted and measure.

Verification (fail-closed, exits nonzero on failure):
  - no NaN / divergence,
  - real pad<->cable contacts exist with nonzero normal force,
  - the grasped segment tracks the gripper (does NOT slip out from the jaws),
  - the cable is actually lifted (lowest vertex rises off the floor).

Usage:
  python3 grasp_demo.py [--video out.mp4]
"""
import argparse
import sys
import numpy as np
import mujoco

XML = "cable_grasp.xml"

# ---- sequence timing (seconds) ----
T_SETTLE = 1.0
T_DESCEND = 0.6
T_CLOSE = 0.6
T_DWELL = 0.5
T_LIFT = 1.5
T_HOLD = 1.5

# ---- control targets ----
DESCEND_Z = -0.293   # base-z joint target so the jaw faces bracket the cable.
                     # base spawns at world z=0.30 (joint pos 0); pads centred on base
                     # origin (half-height 0.015 now). cable rests at world z~0.005, so we
                     # want pad CENTRE ~z=0.007 -> base world z~0.007 -> joint pos ~ -0.293.
                     # pads don't collide with the floor (collision groups), so a pad
                     # bottom slightly below z=0 is fine — no jamming.
LIFT_Z = 0.10        # base-z joint target after lift -> base world z ~0.40 (raise ~0.39 m)
JAW_CLOSE = 0.0225   # pad slide target: each pad moves this far toward centre
                     # open gap (centre-centre) = 0.06; closed = 0.06 - 2*0.0225 = 0.015
                     # cable diameter = 0.010, so this squeezes ~5 mm -> firm pinch

# verification thresholds
MIN_NORMAL_FORCE = 0.05   # N — must have real squeezing contact
MAX_SLIP = 0.02           # m — grasped segment must stay within 2 cm of jaw centre in Y
MIN_LIFT = 0.03           # m — lowest vertex must rise >= 3 cm off the floor


def name2id(m, objtype, name):
    return mujoco.mj_name2id(m, objtype, name)


def cable_body_ids(m):
    ids = []
    for i in range(m.nbody):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
        if nm and (nm.startswith("B_") or nm == "B_first" or nm == "B_last"):
            ids.append(i)
    return ids


def pad_cable_contacts(m, d, pad_left_g, pad_right_g, cable_geoms):
    """Return dict with per-pad normal force, contact count, and mean |normal_x|.

    The contact normal is the first ROW of contact.frame (a 3x3 stored row-major,
    flat length 9). For a true transverse PINCH the normal is along world X (the jaw
    closing axis); for a SCOOP (cable riding on a pad bottom) it is along Z. We measure
    mean |n_x| to distinguish them.
    """
    left_f = right_f = 0.0
    left_n = right_n = 0
    nx_abs = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        on_left = (g1 == pad_left_g and g2 in cable_geoms) or (g2 == pad_left_g and g1 in cable_geoms)
        on_right = (g1 == pad_right_g and g2 in cable_geoms) or (g2 == pad_right_g and g1 in cable_geoms)
        if not (on_left or on_right):
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f6)
        fn = abs(f6[0])
        normal = np.array(c.frame[0:3])  # contact x-axis = normal
        nx_abs.append(abs(normal[0]))
        if on_left:
            left_f += fn; left_n += 1
        if on_right:
            right_f += fn; right_n += 1
    return {
        "left_f": left_f, "right_f": right_f,
        "left_n": left_n, "right_n": right_n,
        "n": left_n + right_n, "total_f": left_f + right_f,
        "mean_nx": float(np.mean(nx_abs)) if nx_abs else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None, help="optional mp4 output path")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)

    # ids
    base_id = name2id(m, mujoco.mjtObj.mjOBJ_BODY, "grip_base")
    aj_l = name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_jaw_left")
    aj_r = name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_jaw_right")
    a_lift = name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_lift")
    pad_left_g = name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad_left_geom")
    pad_right_g = name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad_right_geom")
    cable_geoms = {i for i in range(m.ngeom)
                   if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("G")}
    cable_bodies = cable_body_ids(m)

    dt = m.opt.timestep
    n_settle = int(T_SETTLE / dt)
    n_descend = int(T_DESCEND / dt)
    n_close = int(T_CLOSE / dt)
    n_dwell = int(T_DWELL / dt)
    n_lift = int(T_LIFT / dt)
    n_hold = int(T_HOLD / dt)

    # renderer (optional)
    renderer = None
    frames = []
    if args.video:
        renderer = mujoco.Renderer(m, height=480, width=640)

    # initial control: jaws open, base up
    d.ctrl[aj_l] = 0.0
    d.ctrl[aj_r] = 0.0
    d.ctrl[a_lift] = 0.0  # base stays at spawn z=0.30 (joint pos 0)

    def step_n(n, phase):
        for k in range(n):
            mujoco.mj_step(m, d)
            if not np.all(np.isfinite(d.qpos)):
                print(f"[FAIL] non-finite qpos during {phase} at step {k}")
                sys.exit(2)
            if renderer is not None and (k % 20 == 0):
                renderer.update_scene(d, camera=-1)
                frames.append(renderer.render().copy())

    # --- 1. settle ---
    step_n(n_settle, "settle")
    # record where the cable settled; pick the segment nearest gripper X=0,Y=0
    settled_y = [d.xpos[b][1] for b in cable_bodies]
    settled_z = [d.xpos[b][2] for b in cable_bodies]
    # grasp target = cable body nearest Y=0 (gripper centre)
    grasp_idx = cable_bodies[int(np.argmin([abs(y) for y in settled_y]))]
    floor_z0 = min(settled_z)
    print(f"[settle] cable rest: min z={floor_z0:.4f}  grasp body Y={d.xpos[grasp_idx][1]:.4f}")

    # --- 2. descend (jaws straddle the cable) ---
    d.ctrl[a_lift] = DESCEND_Z
    step_n(n_descend, "descend")
    if args.verbose:
        print(f"[descend] base z={d.xpos[base_id][2]:.4f}")

    # --- 3. close ---
    d.ctrl[aj_l] = JAW_CLOSE
    d.ctrl[aj_r] = -JAW_CLOSE
    step_n(n_close, "close")

    # --- 4. dwell ---
    step_n(n_dwell, "dwell")
    cs = pad_cable_contacts(m, d, pad_left_g, pad_right_g, cable_geoms)
    print(f"[dwell] pad-cable contacts={cs['n']} (L={cs['left_n']} R={cs['right_n']})  "
          f"normal force L/R={cs['left_f']:.3f}/{cs['right_f']:.3f} N  mean|n_x|={cs['mean_nx']:.2f}")
    # capture grasp reference: grasped-body position relative to gripper base.
    # rel_y = position ALONG the cable axis (Y) relative to base -> lengthwise slip.
    # We also record absolute grasped-body Y to detect the cable sliding through jaws.
    base_y = d.xpos[base_id][1]
    rel_y_ref = d.xpos[grasp_idx][1] - base_y
    grasp_y0 = d.xpos[grasp_idx][1]

    # --- 5. lift (slow ramp) ---
    z0 = d.ctrl[a_lift]
    for k in range(n_lift):
        frac = (k + 1) / n_lift
        d.ctrl[a_lift] = z0 + frac * (LIFT_Z - z0)
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            print(f"[FAIL] non-finite during lift at step {k}")
            sys.exit(2)
        if renderer is not None and (k % 20 == 0):
            renderer.update_scene(d, camera=-1)
            frames.append(renderer.render().copy())

    # --- 6. hold + measure ---
    nf_series, slip_series, lift_series = [], [], []
    nx_series, bothpad_series = [], []
    for k in range(n_hold):
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            print(f"[FAIL] non-finite during hold at step {k}")
            sys.exit(2)
        cs = pad_cable_contacts(m, d, pad_left_g, pad_right_g, cable_geoms)
        nf_series.append(cs["total_f"])
        nx_series.append(cs["mean_nx"])
        bothpad_series.append(cs["left_n"] > 0 and cs["right_n"] > 0)
        rel_y = d.xpos[grasp_idx][1] - d.xpos[base_id][1]
        slip_series.append(abs(rel_y - rel_y_ref))
        lift_series.append(min(d.xpos[b][2] for b in cable_bodies) - floor_z0)
        if renderer is not None and (k % 20 == 0):
            renderer.update_scene(d, camera=-1)
            frames.append(renderer.render().copy())

    nf = float(np.mean(nf_series))
    nf_min = float(np.min(nf_series))
    slip = float(np.max(slip_series))           # lengthwise slip rel. to base
    lift = float(np.mean(lift_series[-int(0.3 / dt):]))  # last 0.3 s
    lowest_now = min(d.xpos[b][2] for b in cable_bodies)
    mean_nx = float(np.mean(nx_series))
    both_frac = float(np.mean(bothpad_series))  # fraction of hold with BOTH pads in contact
    abs_slide = abs(d.xpos[grasp_idx][1] - grasp_y0)  # cable sliding through jaws (Y)

    print("\n==================== VERIFICATION ====================")
    print(f"pad-cable contacts (hold end):   {cs['n']}  (L={cs['left_n']} R={cs['right_n']})")
    print(f"normal force  mean / min:        {nf:.3f} / {nf_min:.3f} N")
    print(f"mean |contact normal . x|:       {mean_nx:.3f}  (1=pure transverse pinch, 0=scoop)")
    print(f"fraction of hold with BOTH pads: {both_frac:.2f}")
    print(f"slip of grasped seg vs base (Y): {slip*1000:.2f} mm")
    print(f"cable slide through jaws (|dY|): {abs_slide*1000:.2f} mm")
    print(f"lift of lowest vertex:           {lift*1000:.1f} mm  (lowest z now {lowest_now:.4f})")
    print(f"base z at hold:                  {d.xpos[base_id][2]:.4f}")
    print("------------------------------------------------------")

    ok = True
    def check(cond, msg):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + msg)
        ok = ok and cond

    check(cs["n"] > 0 and nf_min > MIN_NORMAL_FORCE,
          f"real contacts with normal force > {MIN_NORMAL_FORCE} N held throughout")
    check(both_frac > 0.9,
          "BOTH pads in contact >90% of hold (a true two-sided pinch, not a drape)")
    check(mean_nx > 0.7,
          "contact normals are transverse (|n.x|>0.7): a pinch, not a scoop/rest")
    check(slip < MAX_SLIP,
          f"grasped segment tracked the gripper within {MAX_SLIP*1000:.0f} mm")
    check(abs_slide < MAX_SLIP,
          f"cable did not slide lengthwise through the jaws (>{MAX_SLIP*1000:.0f} mm)")
    check(lift > MIN_LIFT,
          f"cable lifted >= {MIN_LIFT*1000:.0f} mm off floor")
    print("======================================================")

    if args.video and frames:
        try:
            import imageio
            fps = int(1.0 / (dt * 20))
            imageio.mimsave(args.video, frames, fps=max(fps, 10))
            print(f"[video] wrote {len(frames)} frames -> {args.video}")
        except ImportError:
            print("[video] imageio not installed; skipping mp4 write")

    if ok:
        print("\nRESULT: SLIP-FREE FRICTION GRASP — cable held and lifted.")
        sys.exit(0)
    else:
        print("\nRESULT: GRASP FAILED — see metrics above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
