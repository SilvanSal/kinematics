"""Forward kinematics of an animated glb: joint world positions for every frame (alignment with SAM output)."""
import numpy as np

from ma.landmarks import _read_glb


def _qmat(q):
    """q (...,4) xyzw -> (...,3,3)"""
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def joint_positions_all(glb):
    """Returns (joint names, (N, J, 3) world positions in glb space)."""
    j, acc = _read_glb(glb)
    nodes = j["nodes"]
    an = j["animations"][0]
    N = max(acc(an["samplers"][c["sampler"]]["output"]).shape[0] for c in an["channels"])
    T = {i: np.tile(np.array(n.get("translation", [0, 0, 0]), float), (N, 1)) for i, n in enumerate(nodes)}
    R = {i: np.tile(np.array(n.get("rotation", [0, 0, 0, 1]), float), (N, 1)) for i, n in enumerate(nodes)}
    S = {i: np.tile(np.array(n.get("scale", [1, 1, 1]), float), (N, 1)) for i, n in enumerate(nodes)}
    for c in an["channels"]:
        out = acc(an["samplers"][c["sampler"]]["output"]).astype(float)
        out = out if len(out) == N else np.repeat(out[:1], N, 0)
        {"translation": T, "rotation": R, "scale": S}[c["target"]["path"]][c["target"]["node"]] = out
    parent = {ch: i for i, n in enumerate(nodes) for ch in n.get("children", [])}
    world = {}

    def W(i):
        if i not in world:
            M = np.zeros((N, 4, 4))
            M[:, :3, :3] = _qmat(R[i]) * S[i][:, None, :]
            M[:, :3, 3] = T[i]
            M[:, 3, 3] = 1
            world[i] = W(parent[i]) @ M if i in parent else M
        return world[i]
    skin = j["skins"][0]
    return [nodes[n]["name"] for n in skin["joints"]], np.stack([W(n)[:, :3, 3] for n in skin["joints"]], 1)
