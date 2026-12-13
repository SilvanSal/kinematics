// "Elastic suit" skin for the MHR body: light grey with thin stripes, black joint markers and head guides.
// Everything is computed from the mesh's REST pose (the `position` attribute of a SkinnedMesh, after morph
// targets, before skinning), so stripes and dots stretch and twist with the body when it moves.
import * as THREE from 'three';

const MAX_MARKERS = 96;

export function makeSkinMaterial({ color = 0xd3d6da, lineColor = 0x8d949c, spacing = 0.045, lineWidth = 0.9 } = {}) {
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.62, metalness: 0 });
  mat.userData.uniforms = {
    uLineColor: { value: new THREE.Color(lineColor) },
    uSpacing: { value: spacing },
    uLineW: { value: lineWidth },
    uMarkers: { value: Array.from({ length: MAX_MARKERS }, () => new THREE.Vector3(1e3, 1e3, 1e3)) },
    uNMarkers: { value: 0 },
    uMarkerR: { value: 0.013 },
    uHeadC: { value: new THREE.Vector3(1e3, 1e3, 1e3) },
    uHeadR: { value: 0.13 },
    uEyeY: { value: 1e3 },
    uEarL: { value: new THREE.Vector3(1e3, 1e3, 1e3) },
    uEarR: { value: new THREE.Vector3(1e3, 1e3, 1e3) },
  };
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, mat.userData.uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vRest;')
      .replace('#include <morphtarget_vertex>', '#include <morphtarget_vertex>\nvRest = transformed;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec3 vRest;
uniform vec3 uLineColor; uniform float uSpacing; uniform float uLineW;
uniform vec3 uMarkers[${MAX_MARKERS}]; uniform int uNMarkers; uniform float uMarkerR;
uniform vec3 uHeadC; uniform float uHeadR; uniform float uEyeY; uniform vec3 uEarL; uniform vec3 uEarR;
float gridLine(float v, float s){ float f = abs(fract(v / s - 0.5) - 0.5) * s; float w = fwidth(v) * uLineW; return 1.0 - smoothstep(0.0, w, f); }
float band(float d, float w){ float aa = fwidth(d); return 1.0 - smoothstep(w - aa, w + aa, abs(d)); }`)
      .replace('#include <color_fragment>', `#include <color_fragment>
{
  // stripes: horizontal rings (constant height) + vertical lines (constant x and constant z) in rest space
  float g = max(gridLine(vRest.y, uSpacing), max(gridLine(vRest.x, uSpacing), gridLine(vRest.z, uSpacing)) * 0.85);
  diffuseColor.rgb = mix(diffuseColor.rgb, uLineColor, g * 0.75);
  // head guides: sagittal midline, eye-height line, ear circles
  float inHead = 1.0 - step(uHeadR, distance(vRest, uHeadC));
  float guide = max(band(vRest.x - uHeadC.x, 0.0022), band(vRest.y - uEyeY, 0.0022)) * inHead;
  guide = max(guide, band(distance(vRest, uEarL) - 0.028, 0.0025));
  guide = max(guide, band(distance(vRest, uEarR) - 0.028, 0.0025));
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.08), guide);
  // joint markers
  for (int i = 0; i < ${MAX_MARKERS}; i++) {
    if (i >= uNMarkers) break;
    float d = distance(vRest, uMarkers[i]);
    float aa = fwidth(d);
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.02), 1.0 - smoothstep(uMarkerR - aa, uMarkerR + aa, d));
  }
}`);
  };
  return mat;
}

// ---- marker placement on the rest mesh -------------------------------------------------------
// joints: { name: {c: Vector3 centre, axis: Vector3 limb direction} } in the mesh's rest (bind) space.
// For each joint, place dots where the surface is furthest in 4 directions perpendicular to the limb:
// front, back, outer side, inner side (e.g. knee: front, both sides, back).
export function placeMarkers(restPositions, joints, { slab = 0.012, maxDist = 0.16 } = {}) {
  const P = restPositions, n = P.count, out = [];
  const v = new THREE.Vector3(), d = new THREE.Vector3();
  const FWD = new THREE.Vector3(0, 0, 1);
  for (const [name, j] of Object.entries(joints)) {
    const axis = j.axis.clone().normalize();
    const front = FWD.clone().sub(axis.clone().multiplyScalar(FWD.dot(axis))).normalize();
    if (front.lengthSq() < 1e-6) front.set(0, 1, 0);
    const side = new THREE.Vector3().crossVectors(axis, front).normalize();
    const dirs = j.dirs || [front, front.clone().negate(), side, side.clone().negate()];
    const best = dirs.map(() => ({ s: -1e9, p: null }));
    for (let i = 0; i < n; i++) {
      v.fromBufferAttribute(P, i); d.subVectors(v, j.c);
      if (Math.abs(d.dot(axis)) > slab || d.length() > maxDist) continue;
      dirs.forEach((dir, k) => { const s = d.dot(dir); if (s > best[k].s) best[k] = { s, p: v.clone() }; });
    }
    best.forEach(b => b.p && out.push(b.p));
  }
  return out;
}

// ---- strategic anatomical landmarks (motion-capture style, cf. Plug-in Gait marker set) ------------------------
// Rest pose: MHR A-pose, facing +Z, Y up, the body's left side at +X. B = bind positions of MHR joints by name.
// Each landmark: a search point p, a surface direction `dir`, and a small window (w1, w2) around p in the two
// directions perpendicular to dir. The landmark is the mesh vertex inside the window that sticks out most along dir.
// Specs come from sport_packs/_body/landmarks.json (shared with the Python analysis: ma/landmarks.py).
export function landmarkSpecs(B, json) {
  const specs = [];
  for (const L of json.landmarks) {
    for (const s of (L.side === 'lr' ? ['l', 'r'] : ['c'])) {
      const mir = s === 'r', p = new THREE.Vector3();
      let ok = true;
      for (const term of L.terms) {
        const name = mir && L.mirror_bone !== false ? term.bone.replace(/^l_/, 'r_') : term.bone;
        const bp = B[name]; if (!bp) { ok = false; break; }
        p.add(new THREE.Vector3(bp.x * term.mul[0], bp.y * term.mul[1], bp.z * term.mul[2]));
      }
      if (!ok) continue;
      const add = L.add || [0, 0, 0];
      p.add(new THREE.Vector3(mir ? -add[0] : add[0], add[1], add[2]));
      const dir = new THREE.Vector3(mir ? -L.dir[0] : L.dir[0], L.dir[1], L.dir[2]).normalize();
      let depth = L.depth ?? 0.5;
      if (L.depth_from_bone_x !== undefined) { const bp = B[mir ? L.terms[0].bone.replace(/^l_/, 'r_') : L.terms[0].bone]; depth = Math.abs(bp.x) + L.depth_from_bone_x; }
      specs.push({ name: s === 'c' ? L.name : `${s}_${L.name}`, p, dir, depth, side: s === 'c' ? null : s });
    }
  }
  return specs;
}

export function placeLandmarks(geometry, B, json) {
  // ray-cast onto the REST surface: start outside the body at p + dir*depth, shoot back along -dir, first hit wins
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
  const rc = new THREE.Raycaster(), pts = [];
  for (const sp of landmarkSpecs(B, json)) {
    const start = sp.p.clone().add(sp.dir.clone().multiplyScalar(sp.depth));
    rc.set(start, sp.dir.clone().negate()); rc.far = sp.depth + 0.25;
    const hit = rc.intersectObject(mesh, false).find(h => !sp.side || (sp.side === 'l' ? h.point.x > 0.005 : h.point.x < -0.005));
    if (hit) pts.push(Object.assign(hit.point.clone(), { name: sp.name }));
  }
  return pts;
}

export function setMarkers(mat, points) {
  const u = mat.userData.uniforms;
  points.slice(0, MAX_MARKERS).forEach((p, i) => u.uMarkers.value[i].copy(p));
  u.uNMarkers.value = Math.min(points.length, MAX_MARKERS);
}

export function setHead(mat, { center, radius, eyeY, earL, earR }) {
  const u = mat.userData.uniforms;
  u.uHeadC.value.copy(center); u.uHeadR.value = radius; u.uEyeY.value = eyeY;
  u.uEarL.value.copy(earL); u.uEarR.value.copy(earR);
}
