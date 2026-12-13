// The 3D stage, ported from the project's demo (scripts/demo3d/template.html): arena, walls, sofa, robots and goal.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Playback, View } from './playback';
import type { StartMessage } from './types';

export type Camera = 'angled' | 'top' | 'follow';

const ACCENT = '#35e0c1', TOUCH = '#ffb547', COUCH = '#c9824f', GOAL = '#3fcf6e';
const FOV = 42;

/** Simulation (x, y, heading) -> three (x, height, -y), with rotation.y = heading. */
const toV = (x: number, y: number, h = 0) => new THREE.Vector3(x, h, -y);

const standard = (color: string, roughness: number, metalness = 0, more: THREE.MeshStandardMaterialParameters = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness, metalness, ...more });

/** Free the GPU memory of everything in a group, then empty it. */
function clear(group: THREE.Object3D) {
  group.traverse((o) => {
    if (o instanceof THREE.Mesh || o instanceof THREE.Line) {
      o.geometry.dispose();
      for (const m of [o.material].flat()) m.dispose();
    }
  });
  group.clear();
}

/** Is a robot (radius r) touching the couch? Distance from its centre to the couch's rectangle, plus 3 cm. */
function touches(rx: number, ry: number, cx: number, cy: number, angle: number, r: number, len: number, wid: number) {
  const c = Math.cos(-angle), s = Math.sin(-angle), dx = rx - cx, dy = ry - cy;
  const lx = Math.abs(c * dx - s * dy) - len / 2, ly = Math.abs(s * dx + c * dy) - wid / 2;
  return Math.hypot(Math.max(lx, 0), Math.max(ly, 0)) + Math.min(Math.max(lx, ly), 0) < r + 0.03;
}

function makeSofa(len: number, wid: number, mat: THREE.Material, base: THREE.Material, seam: THREE.Material, shadow: boolean) {
  const g = new THREE.Group();
  const armW = 0.1, backD = 0.14;
  const add = (sx: number, sy: number, sz: number, x: number, y: number, z: number, m = mat) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), m);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = shadow;
    g.add(mesh);
  };
  add(len, 0.06, wid, 0, 0.05, 0, base);                                       // plinth
  add(len - 2 * armW, 0.12, wid - backD, 0, 0.14, -backD / 2);                 // seat
  add(len, 0.36, backD, 0, 0.26, wid / 2 - backD / 2);                         // backrest
  add(armW, 0.28, wid, -len / 2 + armW / 2, 0.22, 0);                          // arms
  add(armW, 0.28, wid, len / 2 - armW / 2, 0.22, 0);
  add(0.012, 0.005, wid - backD - 0.04, 0, 0.205, -backD / 2, seam);           // between the cushions
  return g;
}

interface Robot { body: THREE.Group; light: THREE.MeshStandardMaterial }

function makeRobot(r: number): Robot {
  const body = new THREE.Group();
  const dark = standard('#1b2129', 0.5, 0.6);
  const light = standard(ACCENT, 1, 0, { emissive: ACCENT, emissiveIntensity: 0.9 });
  const part = (geo: THREE.BufferGeometry, mat: THREE.Material, y: number, x = 0) => {
    const m = new THREE.Mesh(geo, mat);
    m.position.set(x, y, 0);
    body.add(m);
    return m;
  };
  const solid = [
    part(new THREE.CylinderGeometry(r * 0.98, r, 0.07, 40), dark, 0.05),
    part(new THREE.CylinderGeometry(r * 0.9, r * 0.97, 0.1, 40), standard('#d9dee5', 0.35, 0.55), 0.135),
    part(new THREE.SphereGeometry(r * 0.42, 24, 12, 0, Math.PI * 2, 0, Math.PI / 2), dark, 0.185),
  ];
  for (const m of solid) m.castShadow = m.receiveShadow = true;
  part(new THREE.TorusGeometry(r * 0.82, 0.02, 10, 48), light, 0.185).rotation.x = Math.PI / 2;
  part(new THREE.BoxGeometry(0.03, 0.025, r * 0.55),                           // "eye": the way it is heading
    standard('#ffffff', 1, 0, { emissive: '#bff7ff', emissiveIntensity: 1.4 }), 0.15, r * 0.78);
  return { body, light };
}

export class CouchScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 100);
  private controls: OrbitControls;
  private stage = new THREE.Group();     // floor: stays for the life of the scene
  private world = new THREE.Group();     // everything that belongs to one job
  private mode: Camera = 'angled';

  private job: StartMessage | null = null;
  private couch = new THREE.Group();
  private goal = new THREE.Group();
  private robots: Robot[] = [];
  private trail: THREE.Line | null = null;
  private trailFrom = -1;
  private trailCount = 0;

  /** Throws when the browser cannot create a WebGL context. */
  constructor(private canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.scene.background = new THREE.Color('#05070a');
    this.scene.fog = new THREE.Fog('#05070a', 11, 26);

    this.controls = new OrbitControls(this.camera, canvas);
    canvas.style.touchAction = 'pan-y';    // on a phone, swiping up or down still scrolls the page
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 2.5;
    this.controls.maxDistance = 18;

    const key = new THREE.DirectionalLight('#ffffff', 1.6);
    key.position.set(3.5, 9, 4);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 25 });
    key.shadow.bias = -0.0004;
    const rim = new THREE.DirectionalLight('#ffb37a', 0.45);
    rim.position.set(-6, 4, -5);

    const floor = new THREE.Mesh(new THREE.CircleGeometry(30, 64), standard('#07090d', 0.95, 0.1));
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.002;
    floor.receiveShadow = true;
    this.stage.add(floor);
    this.scene.add(new THREE.HemisphereLight('#9fc3ff', '#0a0c10', 0.55), key, rim, this.stage, this.world);
    this.setCamera('angled');
  }

  setCamera(mode: Camera) {
    this.mode = mode;
    if (mode === 'top') this.camera.position.set(0, 11.2, 0.01);
    else if (mode === 'angled') this.camera.position.set(-1.4, 7.3, 8.5);
    else this.camera.position.set(-2.5, 4.2, 4.8);
    if (mode !== 'follow') this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  /** Build the arena, couch and robots of a job. */
  load(job: StartMessage) {
    clear(this.world);
    this.job = job;
    const { arena: [W, L], couch: [len, wid], agent_radius: r, walls } = job.geometry;
    this.buildArena(W, L, walls);

    this.couch = makeSofa(len, wid, standard(COUCH, 0.78, 0.02), standard('#2a2320', 0.8), standard('#8f5532', 0.9), true);
    const ghost = new THREE.MeshBasicMaterial({ color: GOAL, transparent: true, opacity: 0.16, depthWrite: false });
    this.goal = makeSofa(len, wid, ghost, ghost, ghost, false);
    const outline = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(len, 0.01, wid)),
      new THREE.LineBasicMaterial({ color: GOAL }));
    outline.position.y = 0.01;
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.17, 0.2, 48),
      new THREE.MeshBasicMaterial({ color: GOAL, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.015;
    this.goal.add(outline, ring);

    this.robots = Array.from({ length: job.team_size }, () => makeRobot(r));

    const points = new THREE.BufferGeometry();
    points.setAttribute('position', new THREE.BufferAttribute(new Float32Array((job.max_steps + 1) * 3), 3));
    this.trail = new THREE.Line(points, new THREE.LineBasicMaterial({ color: TOUCH, transparent: true, opacity: 0.75 }));
    this.trail.frustumCulled = false;    // its bounds change every frame
    this.trailFrom = -1;
    this.world.add(this.couch, this.goal, this.trail, ...this.robots.map((b) => b.body));
  }

  show(view: View, frames: Playback['frames']) {
    if (!this.job) return;
    const { couch: [len, wid], agent_radius: r } = this.job.geometry;
    const [cx, cy, angle] = view.pose;
    this.couch.position.copy(toV(cx, cy));
    this.couch.rotation.y = angle;
    const [gx, gy, gAngle] = this.job.goals[view.focus];
    this.goal.position.copy(toV(gx, gy));
    this.goal.rotation.y = gAngle;
    this.robots.forEach(({ body, light }, k) => {
      const x = view.pose[3 + 3 * k], y = view.pose[4 + 3 * k];
      body.position.copy(toV(x, y));
      body.rotation.y = view.headings[k];
      const colour = touches(x, y, cx, cy, angle, r, len, wid) ? TOUCH : ACCENT;
      light.color.set(colour);
      light.emissive.set(colour);
    });
    this.drawTrail(view.trail, frames);
    if (this.mode === 'follow') this.controls.target.lerp(toV(cx, cy, 0.2), 0.08);
  }

  render() {
    this.resize();
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    clear(this.world);
    clear(this.stage);
    this.controls.dispose();
    this.renderer.dispose();
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const size = this.renderer.getSize(new THREE.Vector2());
    if (!w || !h || (size.x === w && size.y === h)) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // On a tall, narrow stage, widen the view so the arena's sides stay visible.
    const half = Math.tan(THREE.MathUtils.degToRad(FOV / 2));
    this.camera.fov = 2 * THREE.MathUtils.radToDeg(Math.atan(half / Math.min(1, w / h)));
    this.camera.updateProjectionMatrix();
  }

  private drawTrail({ from, to }: View['trail'], frames: Playback['frames']) {
    if (!this.trail) return;
    if (from !== this.trailFrom) {       // another episode: start its trail afresh
      this.trailFrom = from;
      this.trailCount = 0;
    }
    const pos = this.trail.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (; from + this.trailCount <= to; this.trailCount++) {
      const [x, y] = frames[from + this.trailCount].frame;
      pos.setXYZ(this.trailCount, x, 0.012, -y);
      pos.needsUpdate = true;
    }
    this.trail.geometry.setDrawRange(0, this.trailCount);
  }

  private buildArena(W: number, L: number, walls: number[][]) {
    const hx = W / 2, hy = L / 2;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(W, L), standard('#0d1219', 0.6, 0.25));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    const grid = new THREE.GridHelper(W, W * 2, '#1f6f63', '#15303a');
    grid.position.y = 0.002;
    grid.material.transparent = true;
    grid.material.opacity = 0.55;
    const corners = [toV(-hx, -hy, 0.01), toV(hx, -hy, 0.01), toV(hx, hy, 0.01), toV(-hx, hy, 0.01)];
    const edge = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(corners),
      new THREE.LineBasicMaterial({ color: ACCENT }));
    this.world.add(floor, grid, edge);

    const rail = standard('#0f1a22', 1, 0, { emissive: ACCENT, emissiveIntensity: 0.25, transparent: true, opacity: 0.35 });
    for (const [x, y, sx, sy] of [[0, hy, W, 0.04], [0, -hy, W, 0.04], [hx, 0, 0.04, L], [-hx, 0, 0.04, L]]) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(sx, 0.12, sy), rail);
      m.position.copy(toV(x, y, 0.06));
      this.world.add(m);
    }
    const glass = standard('#1a2430', 0.35, 0.4, { emissive: '#0b2a33', emissiveIntensity: 0.6 });
    const lit = new THREE.LineBasicMaterial({ color: '#4fd8ff' });
    for (const [x, y, halfW, halfH] of walls) {
      const box = new THREE.BoxGeometry(2 * halfW, 0.55, 2 * halfH);
      const wall = new THREE.Mesh(box, glass);
      wall.position.copy(toV(x, y, 0.275));
      wall.castShadow = wall.receiveShadow = true;
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box), lit);
      edges.position.copy(wall.position);
      this.world.add(wall, edges);
    }
  }
}
