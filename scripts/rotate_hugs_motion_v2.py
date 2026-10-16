#!/usr/bin/env python3
"""
Rotate a HUGS motion .npz by rotating ONLY the global_orient (root) and translation.
This keeps the body pose (relative to root) unchanged, fixing the case where arms are
correct but body is rotated 90 degrees relative to them.

Usage:
  python scripts/rotate_hugs_motion_v2.py \
    --input /path/to/hugs_motion.npz \
    --output /path/to/hugs_motion_rot.npz \
    --rx 90  # Rotate root by 90 degrees around X
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def rotate_root(global_orient, transl, rx=0.0, ry=0.0, rz=0.0, center=False, offset=(0.0, 0.0, 0.0), ground=None):
    """Rotate root orientation + translation by Euler XYZ degrees; body pose untouched.
    (T,3) axis-angle, (T,3) -> (T,3), (T,3). ground: shift so min Z of the trajectory equals it."""
    # scipy in float64: the usual fix-up (rx=90, rz=180) is itself a 180 deg rotation, so the composed root sits near
    # the axis-angle singularity at pi, where a hand-rolled float32 rotmat->axis-angle returned garbage on some frames.
    R_fix = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True)  # extrinsic XYZ = Rz @ Ry @ Rx
    global_orient_new = (R_fix * Rotation.from_rotvec(np.asarray(global_orient, np.float64))).as_rotvec().astype(np.float32)
    transl_new = R_fix.apply(np.asarray(transl, np.float64)).astype(np.float32)
    if center:
        transl_new = transl_new - transl_new.mean(axis=0, keepdims=True)
    transl_new = transl_new + np.array(offset, dtype=np.float32)
    if ground is not None:
        transl_new[:, 2] = transl_new[:, 2] - transl_new[:, 2].min() + ground
    return global_orient_new, transl_new


def main():
    parser = argparse.ArgumentParser(
        description="Rotate HUGS motion root-only (keeps body pose relative to root unchanged)"
    )
    parser.add_argument("--input", "-i", required=True, help="Input HUGS motion .npz")
    parser.add_argument("--output", "-o", required=True, help="Output rotated HUGS motion .npz")
    parser.add_argument("--rx", type=float, default=0.0, help="Rotate root X degrees")
    parser.add_argument("--ry", type=float, default=0.0, help="Rotate root Y degrees")
    parser.add_argument("--rz", type=float, default=0.0, help="Rotate root Z degrees")
    parser.add_argument("--center", action="store_true", help="Center translation to mean 0")
    parser.add_argument("--tx", type=float, default=0.0, help="Translate X offset")
    parser.add_argument("--ty", type=float, default=0.0, help="Translate Y offset")
    parser.add_argument("--tz", type=float, default=0.0, help="Translate Z offset")
    parser.add_argument("--ground", type=float, default=None,
                        help="Snap lowest Z frame to this value (e.g. 0.1) to fix floating avatar")
    args = parser.parse_args()

    data = np.load(args.input)
    global_orient = data["global_orient"].astype(np.float32)
    body_pose = data["body_pose"].astype(np.float32)
    transl = data["transl"].astype(np.float32)
    betas = data["betas"].astype(np.float32)

    global_orient_new, transl_new = rotate_root(
        global_orient, transl, args.rx, args.ry, args.rz,
        center=args.center, offset=(args.tx, args.ty, args.tz), ground=args.ground)
    body_pose_new = body_pose.copy()  # body_pose is relative to the root: unchanged
    if args.ground is not None:
        print(f"Ground snap: Z shifted to min={args.ground:.4f}")

    out = {
        "global_orient": global_orient_new.astype(np.float32),
        "body_pose": body_pose_new.astype(np.float32),
        "transl": transl_new.astype(np.float32),
        "betas": betas.astype(np.float32),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **out)
    print(f"Saved root-rotated motion to: {output_path}")


if __name__ == "__main__":
    main()
