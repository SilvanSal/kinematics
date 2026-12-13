// Procedural boxing glove (~14 oz look): padded fist, knuckle roll, separate thumb, cuff with strap.
// Local frame: +Z = toward the knuckles, +X = thumb side, +Y = back of the hand. Units: metres.
import * as THREE from 'three';

export function makeGlove({ color = 0xb3122a, cuffColor = 0x8e0e21, strapColor = 0xf2f2f2 } = {}) {
  const g = new THREE.Group();
  const leather = new THREE.MeshStandardMaterial({ color, roughness: 0.38, metalness: 0.05 });
  const cuffMat = new THREE.MeshStandardMaterial({ color: cuffColor, roughness: 0.45 });
  const strap = new THREE.MeshStandardMaterial({ color: strapColor, roughness: 0.6 });
  // main fist body: rounded, wider than tall, longer toward the knuckles
  const fist = new THREE.Mesh(new THREE.SphereGeometry(0.06, 32, 24), leather);
  fist.scale.set(1.05, 0.95, 1.35); fist.position.set(0, 0.005, 0.075); g.add(fist);
  // knuckle roll: the padded front edge
  const roll = new THREE.Mesh(new THREE.CapsuleGeometry(0.042, 0.06, 8, 20), leather);
  roll.rotation.z = Math.PI / 2; roll.scale.set(1, 1, 0.9); roll.position.set(0, -0.004, 0.128); g.add(roll);
  // palm bulge (fingers curled under)
  const palm = new THREE.Mesh(new THREE.SphereGeometry(0.045, 24, 16), leather);
  palm.scale.set(1.1, 0.8, 1.2); palm.position.set(0, -0.035, 0.095); g.add(palm);
  // thumb: separate capsule along the side, attached to the fist
  const thumb = new THREE.Mesh(new THREE.CapsuleGeometry(0.019, 0.055, 8, 16), leather);
  thumb.position.set(0.058, -0.012, 0.085); thumb.rotation.x = Math.PI / 2 - 0.25; thumb.rotation.z = -0.25; g.add(thumb);
  // cuff around the wrist + strap
  const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.052, 0.085, 28, 1, true), cuffMat);
  cuff.rotation.x = Math.PI / 2; cuff.position.set(0, 0, -0.005); cuffMat.side = THREE.DoubleSide; g.add(cuff);
  const band = new THREE.Mesh(new THREE.TorusGeometry(0.0505, 0.007, 10, 32), strap);
  band.position.set(0, 0, -0.01); g.add(band);
  g.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return g;
}

// Orient a glove in a wrist bone: z toward the middle knuckle, x toward the thumb.
export function attachGlove(wrist, knuckleLocal, thumbLocal, glove) {
  const z = knuckleLocal.clone().normalize();
  const xRaw = thumbLocal.clone().sub(z.clone().multiplyScalar(thumbLocal.dot(z)));
  const x = xRaw.lengthSq() > 1e-8 ? xRaw.normalize() : new THREE.Vector3(1, 0, 0);
  const y = new THREE.Vector3().crossVectors(z, x).normalize();
  const m = new THREE.Matrix4().makeBasis(x, y, z);
  glove.quaternion.setFromRotationMatrix(m);
  const len = knuckleLocal.length();
  glove.scale.setScalar(Math.max(0.8, Math.min(1.25, len / 0.075)));   // scale with the hand size
  glove.position.copy(z.clone().multiplyScalar(len * 0.05));
  wrist.add(glove);
}
