"""The body model (MHR, the one SAM 3D Body uses) in the reduced form the fit needs.

The full model skins 18 439 vertices. A tracked point is a weighted mean of a few of them, so for each point only the
weighted sums ("lumped moments") per joint are needed. The reduction is exact, also for the pose dependent corrections.

    model = load_model()                                   MHR (TorchScript) and the buffers of the SAM head
    body  = Body(model, shapes, scales, heights)           one row per fighter
    X     = body.points(pose, hand, bone, who)             (N,25,3) metres, body frame (y up), root not rotated
    X, J  = body.points(..., jacobian=True)                J (N, 76 joint angles + 28 bone scales, 25, 3)
    V     = body.mesh(R, pose, hand, bone, T, fighter)     all vertices in ring coordinates

The rotation R of the whole body is applied OUTSIDE the model: X_ring = R @ X + T. Reason: SAM returns `global_rot` as
three numbers named "ZYX euler angles" but the model reads them as rotations about x, y, z (Rz Ry Rx).
`sam_rotation` gives the rotation that is really meant.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "models" / "mhr" / "fit_buffers.pt"             # made once from the SAM checkpoint
SAM_REPO = "facebook/sam-3d-body-dinov3"

N_VERTS, N_JOINTS, N_POSE, N_SCALE = 18439, 127, 130, 28
# the tracked points, numbers of the 70 keypoints of SAM 3D Body
# the last two are the middle of the fist = of the glove: half way between the knuckles of index and little finger
POINTS = [(i,) for i in range(21)] + [(41,), (62,), (28, 40), (49, 61)]
NAMES = ("nose l_eye r_eye l_ear r_ear l_shoulder r_shoulder l_elbow r_elbow l_hip r_hip l_knee r_knee l_ankle r_ankle "
         "l_big_toe l_small_toe l_heel r_big_toe r_small_toe r_heel r_wrist l_wrist r_fist l_fist").split()
P = {n: i for i, n in enumerate(NAMES)}
HIPS = [P["l_hip"], P["r_hip"]]
FEET = [[P["l_big_toe"], P["l_small_toe"], P["l_heel"]], [P["r_big_toe"], P["r_small_toe"], P["r_heel"]]]
COCO = [0, 1, 2, 3, 4, 5, 6, 7, 8, 22, 21, 9, 10, 11, 12, 13, 14]        # the 17 YOLO points as numbers of NAMES
LN2 = float(np.log(2.0))


# ------------------------------------------------------------------------------------------------ rotations
def skew(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).unflatten(-1, (3, 3))


def rotation(v):
    """Rotation matrices of rotation vectors (...,3)."""
    a = (v * v).sum(-1).add(1e-16).sqrt()[..., None, None]
    K = skew(v)
    return torch.eye(3, device=v.device, dtype=v.dtype) + torch.sin(a) / a * K + (1 - torch.cos(a)) / a ** 2 * (K @ K)


def left_jacobian(v):
    """How a small change of the rotation vector v turns the rotated body (about the fixed axes)."""
    a2 = (v * v).sum(-1).add(1e-12)[..., None, None]
    a = a2.sqrt()
    K = skew(v)
    small = a < 1e-2
    b = torch.where(small, 0.5 - a2 / 24, (1 - torch.cos(a)) / a2)
    c = torch.where(small, 1 / 6 - a2 / 120, (a - torch.sin(a)) / (a2 * a))
    return torch.eye(3, device=v.device, dtype=v.dtype) + b * K + c * (K @ K)


def euler_xyz(e):
    """Rz(e2) Ry(e1) Rx(e0): what every joint of the model does with its three angles."""
    c, s = torch.cos(e), torch.sin(e)
    cx, cy, cz = c.unbind(-1)
    sx, sy, sz = s.unbind(-1)
    return torch.stack([cy * cz, -cx * sz + sx * sy * cz, sx * sz + cx * sy * cz,
                        cy * sz, cx * cz + sx * sy * sz, -sx * cz + cx * sy * sz,
                        -sy, sx * cy, cx * cy], -1).unflatten(-1, (3, 3))


def angles_xyz(R):
    """The inverse of euler_xyz."""
    return torch.stack([torch.atan2(R[..., 2, 1], R[..., 2, 2]), -torch.asin(R[..., 2, 0].clamp(-1, 1)),
                        torch.atan2(R[..., 1, 0], R[..., 0, 0])], -1)


def euler_axes(e):
    """The axes (rows) about which the three angles turn the joint."""
    c, s = torch.cos(e), torch.sin(e)
    o = torch.zeros_like(c[..., 0])
    return torch.stack([c[..., 1] * c[..., 2], c[..., 1] * s[..., 2], -s[..., 1],
                        -s[..., 2], c[..., 2], o, o, o, o + 1], -1).unflatten(-1, (3, 3))


def pick(kp):
    """The 25 tracked points from the 70 keypoints (...,70,m) of SAM 3D Body."""
    return np.stack([np.asarray(kp)[..., list(p), :].mean(-2) for p in POINTS], -2)


def quat_matrix(q):
    q = q / q.norm(dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).unflatten(-1, (3, 3))


def sam_rotation(global_rot):
    """(N,3) `global_rot` of SAM 3D Body -> (N,3,3) body rotation in SAM's body frame (x, y up, z to the camera)."""
    return euler_xyz(torch.as_tensor(np.asarray(global_rot), dtype=torch.float64)).numpy()


# ------------------------------------------------------------------------------------------------ model files
def load_model():
    """MHR as TorchScript on the CPU, and the few buffers of the SAM head that turn network output into MHR parameters."""
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(SAM_REPO, local_files_only=True))
    mhr = torch.jit.load(str(folder / "assets" / "mhr_model.pt"), map_location="cpu")
    if not TABLES.exists():
        names = ("scale_mean", "scale_comps", "hand_pose_mean", "hand_pose_comps", "hand_joint_idxs_left",
                 "hand_joint_idxs_right", "keypoint_mapping", "faces")
        state = torch.load(folder / "model.ckpt", map_location="cpu", mmap=True, weights_only=False)
        state = state.get("state_dict", state)
        torch.save({n: state["head_pose." + n].clone() for n in names}, TABLES)
    return SimpleNamespace(mhr=mhr, head=torch.load(TABLES, weights_only=True))


def hand_angles(head, hand):
    """(N,108) hand coefficients of SAM -> the 27 + 27 finger angles."""
    from sam_3d_body.models.modules.mhr_utils import compact_cont_to_model_params_hand as decode
    m, C = head["hand_pose_mean"].to(hand), head["hand_pose_comps"].to(hand)
    return torch.cat([decode(m + hand[:, :54] @ C), decode(m + hand[:, 54:] @ C)], 1).to(hand)


class Body:
    """All tables for the tracked points of `F` fighters."""

    def __init__(self, model, shapes, scales, heights=None, device="cpu", dtype=torch.float32, points=POINTS):
        """shapes (F,45), scales (F,28): SAM's coefficients; heights (F) in metres or None (keep the model's own size)."""
        self.model, self.device, self.dtype = model, device, dtype
        mhr, head = model.mhr, model.head
        char = mhr.character_torch
        shapes = torch.as_tensor(np.asarray(shapes), dtype=torch.float64)
        self.bone0 = torch.as_tensor(np.asarray(scales), dtype=dtype, device=device)
        self.shapes = shapes
        self.F, self.K = len(shapes), len(points)
        to = lambda x: x.to(device, dtype)
        self.head = {k: (to(v) if v.is_floating_point() else v.to(device)) for k, v in head.items()
                     if k not in ("keypoint_mapping", "faces")}
        self.finger_cols = torch.cat([self.head["hand_joint_idxs_left"], self.head["hand_joint_idxs_right"]])
        self._skinning(char, mhr, torch.stack([head["keypoint_mapping"][list(p)].double().mean(0) for p in points]), shapes, to)
        self._skeleton(char, to)
        self._columns(char, to)
        self.k = torch.ones(self.F, device=device, dtype=dtype)
        if heights is not None:                                   # the standing body gets the known height
            for a in range(self.F):
                self.k[a] = float(heights[a]) / float(self.standing_height(a, self.bone0[a:a + 1])[0])

    # ---------------------------------------------------------------- tables
    def _skinning(self, char, mhr, mapping, shapes, to):
        """Weighted sums of the skinning over the vertices of each point: one entry per (point, joint) pair."""
        K = self.K
        by_vertex, by_joint = mapping[:, :N_VERTS], mapping[:, N_VERTS:]
        skin = char.linear_blend_skinning
        vert, joint = skin.vert_indices_flattened.long(), skin.skin_indices_flattened.long()
        weight = skin.skin_weights_flattened.double()
        used = (by_vertex.abs() > 0).any(0)[vert]
        vert, joint, weight = vert[used], joint[used], weight[used]
        bind = skin.inverse_bind_pose.double()
        bind_R, bind_t, bind_s = quat_matrix(bind[:, 3:7]), bind[:, :3], bind[:, 7]
        kw = by_vertex[:, vert] * weight                                                  # point x skin entry
        W = torch.zeros(K, N_JOINTS, dtype=torch.double).index_add(1, joint, kw)
        touched = torch.zeros(K, N_JOINTS, dtype=torch.double).index_add(1, joint, kw.abs()) + by_joint.abs() > 0
        self.pair_point, self.pair_joint = torch.nonzero(touched, as_tuple=True)
        n = len(self.pair_point)
        look = torch.full((K, N_JOINTS), -1)
        look[self.pair_point, self.pair_joint] = torch.arange(n)
        moments = []
        for a in range(self.F):
            rest = (char.blend_shape.base_shape.double()[vert]
                    + torch.einsum("nvd,n->vd", char.blend_shape.shape_vectors[:, vert].double(), shapes[a]))
            local = torch.einsum("eij,ej->ei", bind_R[joint], rest * bind_s[joint, None]) + bind_t[joint]
            m = torch.zeros(K, N_JOINTS, 3, dtype=torch.double).index_add(1, joint, kw[..., None] * local[None])
            moments.append(m[self.pair_point, self.pair_joint])
        first, second = (getattr(mhr.pose_correctives_model.pose_dirs_predictor, i) for i in ("0", "2"))
        A = torch.sparse_coo_tensor(first.sparse_indices, first.sparse_weight, first.sparse_shape).to_dense().double()
        push = second.weight.double().reshape(N_VERTS, 3, -1)[vert]
        push = torch.einsum("eij,ejh->eih", bind_R[joint] * bind_s[joint, None, None], push)
        C = torch.zeros(n, 3, push.shape[-1], dtype=torch.double)
        for k in range(K):
            e = torch.nonzero(kw[k])[:, 0]
            if len(e):
                C.index_add_(0, look[k, joint[e]], kw[k, e][:, None, None] * push[e])
        live = C.abs().amax((0, 1)) > 1e-7 * C.abs().max()                                 # hidden units that matter
        select = torch.zeros(K, n, dtype=torch.double)
        select[self.pair_point, torch.arange(n)] = 1
        self.correct_out, self.correct_in = to(C[:, :, live]).flatten(0, 1), to(A[live])
        self.moments, self.pair_weight, self.select = to(torch.stack(moments)), to((W + by_joint)[touched]), to(select)

    def _skeleton(self, char, to):
        """The joints needed for the points, sorted by depth in the tree."""
        sk = char.skeleton
        parent = sk.joint_parents.long().tolist()
        depth = [0] * N_JOINTS
        for j in range(N_JOINTS):
            depth[j] = 0 if parent[j] < 0 else depth[parent[j]] + 1
        need = set()
        for j in set(self.pair_joint.tolist()):
            while j >= 0:
                need.add(j)
                j = parent[j]
        order = sorted(need, key=lambda j: (depth[j], j))
        place = {j: i for i, j in enumerate(order)}
        self.joints = torch.tensor(order, device=self.device)
        self.levels = []
        for d in range(max(depth[j] for j in order) + 1):
            here = [j for j in order if depth[j] == d]
            self.levels.append((torch.tensor([place[j] for j in here], device=self.device),
                                torch.tensor([place.get(parent[j], 0) for j in here], device=self.device)))
        self.pair_place = torch.tensor([place[j] for j in self.pair_joint.tolist()], device=self.device)
        self.offset = to(sk.joint_translation_offsets)[self.joints]
        self.prerot = to(quat_matrix(sk.joint_prerotations.double()))[self.joints]
        below = torch.zeros(len(order), len(order), dtype=torch.double)                    # below[a, j]: j hangs on a
        for j in order:
            a = j
            while a >= 0:
                below[place[a], place[j]] = 1
                a = parent[a]
        self._below = to(below)

    def _columns(self, char, to):
        """Which parameters the fit moves, and which joint channels each of them drives."""
        PT = to(char.parameter_transform.parameter_transform)
        self.PT = PT[:, :204]
        fingers = set(self.finger_cols.tolist())
        self.pose_cols = torch.tensor([q - 6 for q in range(6, 6 + N_POSE)
                                       if q not in fingers and float(PT[:, q].abs().sum()) > 0], device=self.device)
        self.n_pose = len(self.pose_cols)
        cols = torch.cat([self.pose_cols + 6, torch.arange(136, 204, device=self.device)])
        self.n_cols = len(cols)
        table = PT.reshape(N_JOINTS, 7, -1)
        j, channel, q = torch.nonzero(table[self.joints][:, :, cols], as_tuple=True)
        self.channel, self.col, self.gain = channel, q, table[self.joints][:, :, cols][j, channel, q]
        self.moved, self.moved_inv = torch.unique(j, return_inverse=True)
        D = self._below[:, self.pair_place][:, None, :] * self.select[None]                # joint, point, pair
        self.lift = D[self.moved].reshape(-1, D.shape[-1])
        self.lift_w = (self.lift @ self.pair_weight).reshape(1, len(self.moved), self.K, 1)
        turn = table[2:, 3:6][:, :, cols]                                                  # angles that move corrections
        seen = self.correct_in.abs().sum(0).reshape(-1, 6).sum(1) > 0
        self.cj, self.ca, self.cq = torch.nonzero(turn * seen[:, None, None], as_tuple=True)
        self.cgain = turn[self.cj, self.ca, self.cq]
        six = 6 * self.cj[:, None] + torch.arange(6, device=self.device)
        self.cin = self.correct_in[:, six.reshape(-1)].reshape(-1, len(self.cj), 6)

    # ---------------------------------------------------------------- parameters
    def parameters(self, pose, fingers, bone):
        """pose (N,130), fingers (N,54) from `hand_angles`, bone (N,28) -> MHR parameters (N,204), body not rotated."""
        full = torch.cat([torch.zeros(len(pose), 6, device=self.device, dtype=self.dtype), pose[:, :N_POSE],
                          self.head["scale_mean"] + bone @ self.head["scale_comps"]], 1)
        full[:, self.finger_cols] = fingers
        return full

    # ---------------------------------------------------------------- points and derivatives
    def points(self, params, who, jacobian=False):
        """params (N,204) from `parameters`, who (N) fighter number -> X (N,K,3) metres in the body frame.
        jacobian: also dX / d(joint angles, 28 bone scales): (N, n_pose + 28, K, 3)."""
        N = len(params)
        channels = (params @ self.PT.T).reshape(N, N_JOINTS, 7)
        turn = euler_xyz(channels[:, 2:, 3:6])
        six = torch.cat([turn[..., 0], turn[..., 1]], -1)
        six = six - torch.tensor([1.0, 0, 0, 0, 1, 0], device=self.device, dtype=self.dtype)
        hidden = torch.relu(six.flatten(1) @ self.correct_in.T)
        local = self.moments[who] + (hidden @ self.correct_out.T).reshape(N, -1, 3)
        ch = channels[:, self.joints]
        angle = ch[..., 3:6]
        lt, lR, ls = ch[..., :3] + self.offset, self.prerot @ euler_xyz(angle), torch.exp2(ch[..., 6])
        R, t, s = torch.empty_like(lR), torch.empty_like(lt), torch.empty_like(ls)
        parent_R = torch.eye(3, device=self.device, dtype=self.dtype).expand(N, len(self.joints), 3, 3).clone()
        parent_s = torch.ones_like(s)
        for i, (a, p) in enumerate(self.levels):
            if i == 0:
                R[:, a], t[:, a], s[:, a] = lR[:, a], lt[:, a], ls[:, a]
                continue
            Rp, sp = R[:, p], s[:, p]
            parent_R[:, a], parent_s[:, a] = Rp, sp
            R[:, a] = Rp @ lR[:, a]
            t[:, a] = t[:, p] + sp[..., None] * (Rp @ lt[:, a, :, None])[..., 0]
            s[:, a] = sp * ls[:, a]
        Q = R[:, self.pair_place] * s[:, self.pair_place][..., None, None]
        part = self.pair_weight[:, None] * t[:, self.pair_place] + (Q @ local[..., None])[..., 0]
        k = self.k[who][:, None, None] / 100                                               # the model is in cm
        X = (self.select @ part) * k
        if not jacobian:
            return X

        # each parameter turns, shifts or stretches everything below its joint
        arm = (self.lift @ part).reshape(N, len(self.moved), self.K, 3) - self.lift_w * t[:, self.moved][:, :, None]
        axes = euler_axes(angle[:, self.moved]) @ (parent_R[:, self.moved] @ self.prerot[self.moved]).mT
        shift = parent_s[:, self.moved][..., None, None] * parent_R[:, self.moved].mT
        J = torch.zeros(N, self.n_cols, self.K, 3, device=self.device, dtype=self.dtype)
        for lo, hi in ((0, 3), (3, 6), (6, 7)):
            z = torch.nonzero((self.channel >= lo) & (self.channel < hi))[:, 0]
            if not len(z):
                continue
            u, c = self.moved_inv[z], self.channel[z]
            if lo == 0:
                d = self.lift_w[:, u] * shift[:, u, c][:, :, None]
            elif lo == 3:
                d = torch.linalg.cross(axes[:, u, c - 3][:, :, None].expand(-1, -1, self.K, -1), arm[:, u], dim=-1)
            else:
                d = arm[:, u] * LN2
            J.index_add_(1, self.col[z], d * self.gain[z][:, None, None])

        # pose dependent corrections of the skin
        f = turn[:, self.cj]
        ax = euler_axes(channels[:, 2:, 3:6][:, self.cj])[:, torch.arange(len(self.cj), device=self.device), self.ca]
        d6 = torch.cat([torch.linalg.cross(ax, f[..., 0], dim=-1), torch.linalg.cross(ax, f[..., 1], dim=-1)], -1)
        dh = torch.einsum("nzq,hzq->nzh", d6, self.cin) * (hidden > 0).to(self.dtype)[:, None]
        dm = torch.zeros(N, self.n_cols, len(self.pair_place), 3, device=self.device, dtype=self.dtype)
        dm.index_add_(1, self.cq, (dh @ self.correct_out.T).reshape(N, len(self.cj), -1, 3) * self.cgain[:, None, None])
        used = torch.unique(self.cq)
        J[:, used] += torch.einsum("kp,nqpi->nqki", self.select, torch.einsum("npij,nqpj->nqpi", Q, dm[:, used]))

        J = J * k[:, None]
        bones = torch.einsum("bs,nskc->nbkc", self.head["scale_comps"], J[:, self.n_pose:])
        return X, torch.cat([J[:, :self.n_pose], bones], 1)

    # ---------------------------------------------------------------- full surface
    def standing_height(self, fighter, bone):
        """Height in metres (before the factor k) of the upright body with the bone scales (N,28)."""
        zero = lambda n: torch.zeros(len(bone), n, device=self.device, dtype=self.dtype)
        y = self._vertices(self.parameters(zero(N_POSE), zero(54), bone), fighter)[:, :, 1]
        return y.amax(1) - y.amin(1)

    def _vertices(self, params, fighter):
        with torch.no_grad():
            shape = self.shapes[fighter].float()[None].expand(len(params), -1)
            return self.model.mhr(shape, params.float().cpu(), torch.zeros(len(params), 72))[0] / 100

    def mesh(self, R, params, T, fighter):
        """All vertices (N,18439,3) of one fighter in ring coordinates; params from `parameters`."""
        v = self._vertices(params, fighter) * float(self.k[fighter])
        return torch.einsum("nij,nvj->nvi", R.float().cpu(), v) + T.float().cpu()[:, None]
