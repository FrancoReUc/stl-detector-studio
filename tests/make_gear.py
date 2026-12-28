"""Write a gear as an ASCII STL, to try the studio without a CAD file."""

import sys

import numpy as np


def gear(teeth=12, outer=30.0, root=23.0, bore=8.0, thickness=10.0):
    steps = teeth * 4
    angle = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    radius = np.where(np.arange(steps) % 4 < 2, outer, root)
    out = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    inner = bore * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    tris = []
    for i in range(steps):
        j = (i + 1) % steps
        o0, o1, i0, i1 = out[i], out[j], inner[i], inner[j]
        for z, flip in ((0.0, True), (thickness, False)):
            for tri in ((i0, o0, o1), (i0, o1, i1)):
                points = [(*p, z) for p in tri]
                tris.append(points[::-1] if flip else points)
        for a, b in ((o0, o1), (i1, i0)):
            tris.append([(*a, 0.0), (*b, 0.0), (*b, thickness)])
            tris.append([(*a, 0.0), (*b, thickness), (*a, thickness)])
    return tris


def main():
    with open(sys.argv[1], "w") as handle:
        handle.write("solid gear\n")
        for tri in gear():
            handle.write("facet normal 0 0 0\nouter loop\n")
            handle.writelines(f"vertex {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in tri)
            handle.write("endloop\nendfacet\n")
        handle.write("endsolid gear\n")


if __name__ == "__main__":
    main()
