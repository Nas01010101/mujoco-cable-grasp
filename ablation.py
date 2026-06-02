#!/usr/bin/env python3
"""
ablation.py — answer Q2 (which contact params HOLD the cable) and Q3 (does the cable
plugin's bend/twist fight a static pinch) by toggling ONE knob at a time off the
verified baseline and re-measuring slip / lift / normal force.

Each variant runs the same settle->descend->close->dwell->lift->hold sequence as
grasp_demo.py (logic duplicated minimally here, headless) and reports:
  HOLD  = lifted > 30 mm AND lengthwise slide < 20 mm AND both pads in contact
  metrics: normal force, lengthwise slide (mm), lift (mm)

This is the evidence behind the README param table.
"""
import numpy as np
import mujoco
import xml.etree.ElementTree as ET
import copy

BASE = "cable_grasp.xml"

# sequence timing
T = dict(settle=1.0, descend=0.6, close=0.6, dwell=0.5, lift=1.5, hold=1.0)
DESCEND_Z, LIFT_Z, JAW = -0.293, 0.10, 0.0225


def load_base_tree():
    return ET.parse(BASE)


def set_option(tree, **kw):
    opt = tree.getroot().find("option")
    for k, v in kw.items():
        opt.set(k, str(v))


def set_cable_geom(tree, **kw):
    for comp in tree.getroot().iter("composite"):
        g = comp.find("geom")
        for k, v in kw.items():
            g.set(k, str(v))


def set_plugin_cfg(tree, key, value):
    for cfg in tree.getroot().iter("config"):
        if cfg.get("key") == key:
            cfg.set("value", str(value))


def set_pad_solref(tree, solref):
    # default class "pad" geom
    for d in tree.getroot().iter("default"):
        if d.get("class") == "pad":
            d.find("geom").set("solref", solref)


def run(tree):
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    try:
        m = mujoco.MjModel.from_xml_string(xml)
    except Exception as e:
        return {"error": str(e)[:80]}
    d = mujoco.MjData(m)
    dt = m.opt.timestep
    aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    ajl, ajr, al = aid("act_jaw_left"), aid("act_jaw_right"), aid("act_lift")
    plg, prg = gid("pad_left_geom"), gid("pad_right_geom")
    base = bid("grip_base")
    cab_b = [b for b in range(m.nbody)
             if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("B")]
    cab_g = {i for i in range(m.ngeom)
             if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("G")}

    def contacts():
        lf = rf = ln = rn = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            ol = (c.geom1 == plg and c.geom2 in cab_g) or (c.geom2 == plg and c.geom1 in cab_g)
            orr = (c.geom1 == prg and c.geom2 in cab_g) or (c.geom2 == prg and c.geom1 in cab_g)
            if not (ol or orr):
                continue
            f6 = np.zeros(6); mujoco.mj_contactForce(m, d, i, f6); fn = abs(f6[0])
            if ol: lf += fn; ln += 1
            if orr: rf += fn; rn += 1
        return lf, rf, ln, rn

    def steps(n):
        for _ in range(n):
            mujoco.mj_step(m, d)
            if not np.all(np.isfinite(d.qpos)):
                return False
        return True

    if not steps(int(T["settle"] / dt)):
        return {"diverged": True}
    floor_z0 = min(d.xpos[b][2] for b in cab_b)
    grasp = cab_b[int(np.argmin([abs(d.xpos[b][1]) for b in cab_b]))]
    d.ctrl[al] = DESCEND_Z
    steps(int(T["descend"] / dt))
    d.ctrl[ajl] = JAW; d.ctrl[ajr] = -JAW
    steps(int(T["close"] / dt))
    steps(int(T["dwell"] / dt))
    grasp_y0 = d.xpos[grasp][1]
    z0 = d.ctrl[al]
    nl = int(T["lift"] / dt)
    for k in range(nl):
        d.ctrl[al] = z0 + (k + 1) / nl * (LIFT_Z - z0)
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            return {"diverged": True}
    nf, both = [], []
    for _ in range(int(T["hold"] / dt)):
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            return {"diverged": True}
        lf, rf, ln, rn = contacts()
        nf.append(lf + rf); both.append(ln > 0 and rn > 0)
    lift = min(d.xpos[b][2] for b in cab_b) - floor_z0
    slide = abs(d.xpos[grasp][1] - grasp_y0)
    hold = (lift > 0.03) and (slide < 0.02) and (np.mean(both) > 0.9) and (np.min(nf) > 0.05)
    return {"hold": bool(hold), "nf": float(np.mean(nf)), "nf_min": float(np.min(nf)),
            "slide_mm": float(slide * 1000), "lift_mm": float(lift * 1000),
            "both_frac": float(np.mean(both))}


def show(label, r):
    if "error" in r:
        print(f"  {label:42s} XML ERROR: {r['error']}")
    elif r.get("diverged"):
        print(f"  {label:42s} DIVERGED")
    else:
        v = "HOLD " if r["hold"] else "SLIP "
        print(f"  {label:42s} {v} nf={r['nf']:.2f}N slide={r['slide_mm']:.1f}mm "
              f"lift={r['lift_mm']:.0f}mm both={r['both_frac']:.2f}")


def main():
    print("BASELINE (verified config):")
    show("baseline", run(load_base_tree()))

    print("\nQ2a — friction cone (impratio / cone):")
    for cone, impr in [("pyramidal", 1), ("elliptic", 1), ("elliptic", 5),
                       ("elliptic", 30), ("elliptic", 100)]:
        t = load_base_tree(); set_option(t, cone=cone, impratio=impr)
        show(f"cone={cone} impratio={impr}", run(t))

    print("\nQ2b — noslip solver iterations:")
    for ni in [0, 1, 5, 20, 50]:
        t = load_base_tree(); set_option(t, noslip_iterations=ni)
        show(f"noslip_iterations={ni}", run(t))

    print("\nQ2c — condim on the cable<->pad contact:")
    for cd in [1, 3, 4, 6]:
        t = load_base_tree(); set_cable_geom(t, condim=cd)
        # pads also need >= this condim; set via default class pad
        for dd in t.getroot().iter("default"):
            if dd.get("class") == "pad":
                dd.find("geom").set("condim", str(cd))
        show(f"condim={cd}", run(t))

    print("\nQ2d — tangential (sliding) friction coefficient:")
    for mu in [0.3, 0.5, 1.0, 2.0, 4.0]:
        t = load_base_tree()
        set_cable_geom(t, friction=f"{mu} 0.1 0.01")
        for dd in t.getroot().iter("default"):
            if dd.get("class") == "pad":
                dd.find("geom").set("friction", f"{mu} 0.1 0.01")
        show(f"mu_slide={mu}", run(t))

    print("\nQ2e — pad contact stiffness (solref timeconst):")
    for sr in ["0.005 1", "0.01 1", "0.015 1", "0.02 1", "0.04 1"]:
        t = load_base_tree(); set_pad_solref(t, sr)
        show(f"pad solref={sr}", run(t))

    print("\nQ2f — integrator:")
    for ig in ["Euler", "implicitfast", "implicit"]:
        t = load_base_tree(); set_option(t, integrator=ig)
        show(f"integrator={ig}", run(t))

    print("\nQ3 — does the cable plugin bend/twist stiffness fight the pinch?")
    for bend in ["4e5", "4e6", "4e7"]:
        t = load_base_tree(); set_plugin_cfg(t, "bend", bend)
        show(f"bend={bend} (twist=1e7)", run(t))
    for twist in ["1e6", "1e7", "1e8"]:
        t = load_base_tree(); set_plugin_cfg(t, "twist", twist)
        show(f"twist={twist} (bend=4e6)", run(t))


if __name__ == "__main__":
    main()
