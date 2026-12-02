/**
 * Lazy-loaded Three.js 3D Engine for RetinaGuard.
 * Strictly ONE WebGLRenderer and ONE <canvas> for the entire app.
 * Uses scissor/viewport rendering to place 3D scenes into registered DOM slots,
 * plus an ambient background of soft translucent teal spheres behind opaque cards.
 */
import {
  AmbientLight,
  BufferGeometry,
  CanvasTexture,
  Color,
  DirectionalLight,
  Float32BufferAttribute,
  Group,
  Line,
  LineBasicMaterial,
  MathUtils,
  Mesh,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  PointLight,
  Scene,
  SphereGeometry,
  SRGBColorSpace,
  TorusGeometry,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TOKENS, getUrgencyTokens } from "../tokens";
import type { AgentTraceItem } from "../TracePanel";

export type SceneSlotKind =
  | "login-eye"
  | "capture-eye"
  | "analysing-eye"
  | "result-orb"
  | "pipeline-graph";

export interface SlotState {
  kind: SceneSlotKind;
  rect: DOMRect;
  visible: boolean;
  urgency?: string | null;
  isUncertain?: boolean;
  trace?: AgentTraceItem[];
  pipelineState?: "standby" | "running" | "done";
}

export interface ProjectedNode2D {
  id: string;
  label: string;
  x: number;
  y: number;
  status: string;
  duration_ms?: number;
}

function createProceduralRetinaTexture(): CanvasTexture {
  const size = 512;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d")!;

  // Base gradient (warm retinal fundus transitioning to teal sclera)
  const bg = ctx.createRadialGradient(size * 0.5, size * 0.5, 20, size * 0.5, size * 0.5, size * 0.5);
  bg.addColorStop(0, TOKENS.eye.fundusBase);
  bg.addColorStop(0.62, TOKENS.eye.fundusEdge);
  bg.addColorStop(0.78, TOKENS.eye.irisOuter);
  bg.addColorStop(1, TOKENS.eye.sclera);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, size, size);

  // Subtle choroidal texture mottling
  for (let i = 0; i < 65; i++) {
    const x = (Math.sin(i * 12.9898) * 0.5 + 0.5) * size;
    const y = (Math.cos(i * 78.233) * 0.5 + 0.5) * size;
    const r = 10 + (i % 18);
    ctx.fillStyle = i % 2 === 0 ? "rgba(255, 180, 140, 0.04)" : "rgba(40, 10, 10, 0.06)";
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Optic Disc (bright cream-yellow) + Cup
  const discX = size * 0.36;
  const discY = size * 0.5;
  const discGrad = ctx.createRadialGradient(discX, discY, 4, discX, discY, 34);
  discGrad.addColorStop(0, TOKENS.eye.opticCup);
  discGrad.addColorStop(0.65, TOKENS.eye.opticDisc);
  discGrad.addColorStop(1, "rgba(253, 230, 138, 0)");
  ctx.fillStyle = discGrad;
  ctx.beginPath();
  ctx.arc(discX, discY, 34, 0, Math.PI * 2);
  ctx.fill();

  // Macula & Fovea
  const macX = size * 0.64;
  const macY = size * 0.51;
  const macGrad = ctx.createRadialGradient(macX, macY, 2, macX, macY, 32);
  macGrad.addColorStop(0, TOKENS.eye.fovea);
  macGrad.addColorStop(0.5, TOKENS.eye.macula);
  macGrad.addColorStop(1, "rgba(94, 30, 20, 0)");
  ctx.fillStyle = macGrad;
  ctx.beginPath();
  ctx.arc(macX, macY, 32, 0, Math.PI * 2);
  ctx.fill();

  // Retinal Vessels branching from Optic Disc
  const drawVessel = (pts: [number, number][], width: number, color: string) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length - 1; i++) {
      const xc = (pts[i][0] + pts[i + 1][0]) / 2;
      const yc = (pts[i][1] + pts[i + 1][1]) / 2;
      ctx.quadraticCurveTo(pts[i][0], pts[i][1], xc, yc);
    }
    const last = pts[pts.length - 1];
    ctx.lineTo(last[0], last[1]);
    ctx.stroke();
  };

  // Superior & Inferior Temporal Arcades
  drawVessel([[discX, discY - 6], [size * 0.44, size * 0.30], [size * 0.62, size * 0.24], [size * 0.78, size * 0.34]], 5, TOKENS.eye.vessels);
  drawVessel([[discX, discY + 6], [size * 0.44, size * 0.70], [size * 0.62, size * 0.76], [size * 0.78, size * 0.66]], 5, TOKENS.eye.vessels);
  // Secondary branches
  drawVessel([[discX, discY - 4], [size * 0.48, size * 0.40], [size * 0.60, size * 0.42]], 2.8, TOKENS.eye.vesselsLight);
  drawVessel([[discX, discY + 4], [size * 0.48, size * 0.60], [size * 0.60, size * 0.58]], 2.8, TOKENS.eye.vesselsLight);
  // Nasal branches
  drawVessel([[discX - 6, discY - 4], [size * 0.24, size * 0.38], [size * 0.16, size * 0.36]], 3.2, TOKENS.eye.vessels);
  drawVessel([[discX - 6, discY + 4], [size * 0.24, size * 0.62], [size * 0.16, size * 0.64]], 3.2, TOKENS.eye.vessels);
  // Fine twigs
  drawVessel([[size * 0.52, size * 0.27], [size * 0.58, size * 0.35], [size * 0.63, size * 0.37]], 1.8, TOKENS.eye.vesselsLight);
  drawVessel([[size * 0.52, size * 0.73], [size * 0.58, size * 0.65], [size * 0.63, size * 0.63]], 1.8, TOKENS.eye.vesselsLight);

  const tex = new CanvasTexture(c);
  tex.colorSpace = SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

const PIPELINE_NODE_DEFS = [
  { id: "vision", key: "vision", label: "Vision", pos: new Vector3(-2.8, 0.22, 0), color: TOKENS.pipeline.nodes.vision },
  { id: "guideline", key: "guideline", label: "Guidelines", pos: new Vector3(-1.4, 0.22, 0), color: TOKENS.pipeline.nodes.guideline },
  { id: "safety", key: "safety", label: "Safety", pos: new Vector3(0.0, 0.22, 0), color: TOKENS.pipeline.nodes.safety },
  { id: "audit", key: "audit", label: "Audit", pos: new Vector3(1.4, 0.22, 0), color: TOKENS.pipeline.nodes.audit },
  { id: "voice", key: "voice", label: "Voice", pos: new Vector3(2.8, 0.22, 0), color: TOKENS.pipeline.nodes.voice },
];

export class SharedScene3DEngine {
  private renderer: WebGLRenderer;
  private rafId: number | null = null;
  private lastFrameTime = 0;
  private startTime = performance.now();
  private disposed = false;
  private tabHidden = false;
  private pointerX = 0;
  private pointerY = 0;
  private tiltX = 0;
  private tiltY = 0;
  private isMobile = false;

  // Ambient scene
  private ambientScene: Scene;
  private ambientCamera: PerspectiveCamera;
  private ambientSpheres: Array<{ mesh: Mesh; baseX: number; baseY: number; speed: number; phase: number }> = [];

  // Eye scene
  private eyeScene: Scene;
  private eyeCamera: PerspectiveCamera;
  private eyeGroup: Group;
  private eyeInnerMesh: Mesh;
  private eyeGlassMesh: Mesh;
  private scanRingMesh: Mesh;
  private retinaTexture: CanvasTexture;

  // Orb scene
  private orbScene: Scene;
  private orbCamera: PerspectiveCamera;
  private orbMesh: Mesh;
  private orbHaloMesh: Mesh;
  private orbMaterial: MeshStandardMaterial;

  // Pipeline 3D scene
  private pipeScene: Scene;
  private pipeCamera: PerspectiveCamera;
  private pipeControls: OrbitControls | null = null;
  private pipeNodeMeshes: Array<{
    id: string;
    key: string;
    label: string;
    mesh: Mesh;
    ring: Mesh;
    mat: MeshPhysicalMaterial;
    ringMat: MeshBasicMaterial;
    baseColor: string;
  }> = [];
  private pipeEdges: Array<{ from: Vector3; to: Vector3; line: Line; mat: LineBasicMaterial }> = [];
  private pipeEarlyExitLine: Line | null = null;
  private pipePulseMesh: Mesh;
  private pipePulseMat: MeshBasicMaterial;
  private pipeReplayStart = 0;

  // Container sizing via ResizeObserver
  private containerEl: HTMLElement | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private viewportWidth = 0;
  private viewportHeight = 0;

  // Active slot + callbacks
  private activeSlot: SlotState | null = null;
  private onProjectNodes?: (nodes: ProjectedNode2D[]) => void;

  // Disposables registry
  private geometries: BufferGeometry[] = [];
  private materials: Array<{ dispose: () => void }> = [];

  constructor(
    canvas: HTMLCanvasElement,
    orbitTargetEl?: HTMLElement | null,
    onProjectNodes?: (nodes: ProjectedNode2D[]) => void
  ) {
    this.onProjectNodes = onProjectNodes;
    this.isMobile = typeof window !== "undefined" && window.innerWidth < 768;

    this.renderer = new WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    this.containerEl = canvas.parentElement;
    const initW = this.containerEl?.clientWidth || window.innerWidth;
    const initH = this.containerEl?.clientHeight || window.innerHeight;
    this.viewportWidth = initW;
    this.viewportHeight = initH;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(initW, initH, true);
    this.renderer.setScissorTest(true);

    // 1. Ambient Scene (soft translucent teal spheres behind opaque cards)
    this.ambientScene = new Scene();
    this.ambientCamera = new PerspectiveCamera(45, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 100);
    this.ambientCamera.position.set(0, 0, 12);

    const ambLight = new AmbientLight(0xffffff, 1.1);
    this.ambientScene.add(ambLight);

    const sphereGeo = new SphereGeometry(1, 24, 24);
    this.geometries.push(sphereGeo);
    const spherePositions = [
      { x: -4.2, y: 2.3, z: -2, scale: 1.5, speed: 0.35, phase: 0.0 },
      { x: 4.5, y: 1.8, z: -3, scale: 1.9, speed: 0.28, phase: 1.4 },
      { x: -3.2, y: -2.6, z: -2.5, scale: 1.3, speed: 0.42, phase: 2.8 },
      { x: 3.6, y: -2.2, z: -1.5, scale: 1.15, speed: 0.38, phase: 4.1 },
      { x: 0.4, y: 3.4, z: -4, scale: 1.7, speed: 0.25, phase: 5.2 },
    ];
    for (const sp of spherePositions) {
      const mat = new MeshBasicMaterial({
        color: new Color(sp.phase % 2 === 0 ? TOKENS.eye.ambientSphere : TOKENS.eye.ambientSphereLight),
        transparent: true,
        opacity: 0.085,
        depthWrite: false,
      });
      this.materials.push(mat);
      const mesh = new Mesh(sphereGeo, mat);
      mesh.position.set(sp.x, sp.y, sp.z);
      mesh.scale.setScalar(sp.scale);
      this.ambientScene.add(mesh);
      this.ambientSpheres.push({ mesh, baseX: sp.x, baseY: sp.y, speed: sp.speed, phase: sp.phase });
    }

    // 2. Eye Scene (Login, Capture, Analysing)
    this.eyeScene = new Scene();
    this.eyeCamera = new PerspectiveCamera(38, 1, 0.1, 50);
    this.eyeCamera.position.set(0, 0, 4.1);

    this.eyeScene.add(new AmbientLight(0xffffff, 0.9));
    const eyeDir = new DirectionalLight(0xffffff, 1.4);
    eyeDir.position.set(3, 4, 5);
    this.eyeScene.add(eyeDir);
    const eyeRim = new PointLight(new Color(TOKENS.eye.irisInner), 1.2, 10);
    eyeRim.position.set(-3, -2, 3);
    this.eyeScene.add(eyeRim);

    this.eyeGroup = new Group();
    this.eyeScene.add(this.eyeGroup);

    this.retinaTexture = createProceduralRetinaTexture();
    const eyeGeo = new SphereGeometry(1.15, 48, 48);
    this.geometries.push(eyeGeo);
    const eyeMat = new MeshStandardMaterial({
      map: this.retinaTexture,
      roughness: 0.35,
      metalness: 0.05,
    });
    this.materials.push(eyeMat);
    this.eyeInnerMesh = new Mesh(eyeGeo, eyeMat);
    // Rotate sphere so procedural front faces camera (+Z)
    this.eyeInnerMesh.rotation.y = -Math.PI / 2;
    this.eyeGroup.add(this.eyeInnerMesh);

    const glassGeo = new SphereGeometry(1.22, 48, 48);
    this.geometries.push(glassGeo);
    const glassMat = new MeshPhysicalMaterial({
      color: new Color(TOKENS.card),
      transparent: true,
      opacity: 0.18,
      roughness: 0.06,
      metalness: 0.0,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
    });
    this.materials.push(glassMat);
    this.eyeGlassMesh = new Mesh(glassGeo, glassMat);
    this.eyeGroup.add(this.eyeGlassMesh);

    // Analysing scanning ring
    const ringGeo = new TorusGeometry(1.36, 0.035, 16, 64);
    this.geometries.push(ringGeo);
    const ringMat = new MeshBasicMaterial({
      color: new Color(TOKENS.eye.scanRing),
      transparent: true,
      opacity: 0.92,
    });
    this.materials.push(ringMat);
    this.scanRingMesh = new Mesh(ringGeo, ringMat);
    this.scanRingMesh.rotation.x = Math.PI / 2;
    this.scanRingMesh.visible = false;
    this.eyeScene.add(this.scanRingMesh);

    // 3. Result Urgency Orb Scene
    this.orbScene = new Scene();
    this.orbCamera = new PerspectiveCamera(35, 1, 0.1, 30);
    this.orbCamera.position.set(0, 0, 3.6);
    this.orbScene.add(new AmbientLight(0xffffff, 0.85));
    const orbDir = new DirectionalLight(0xffffff, 1.5);
    orbDir.position.set(2.5, 3.5, 4);
    this.orbScene.add(orbDir);

    const orbGeo = new SphereGeometry(0.88, 36, 36);
    this.geometries.push(orbGeo);
    this.orbMaterial = new MeshStandardMaterial({
      color: new Color(TOKENS.urgency.ROUTINE.orb),
      emissive: new Color(TOKENS.urgency.ROUTINE.orbEmissive),
      emissiveIntensity: 0.3,
      roughness: 0.22,
      metalness: 0.15,
    });
    this.materials.push(this.orbMaterial);
    this.orbMesh = new Mesh(orbGeo, this.orbMaterial);
    this.orbScene.add(this.orbMesh);

    const haloGeo = new TorusGeometry(1.12, 0.025, 12, 48);
    this.geometries.push(haloGeo);
    const haloMat = new MeshBasicMaterial({
      color: new Color(TOKENS.primary),
      transparent: true,
      opacity: 0.28,
    });
    this.materials.push(haloMat);
    this.orbHaloMesh = new Mesh(haloGeo, haloMat);
    this.orbHaloMesh.rotation.x = Math.PI / 2.6;
    this.orbScene.add(this.orbHaloMesh);

    // 4. Pipeline 3D Scene (light transparent stage with 5 white glass orbs + teal outline + lines + pulse)
    this.pipeScene = new Scene();
    this.pipeScene.background = null;
    this.pipeCamera = new PerspectiveCamera(38, 16 / 9, 0.1, 50);
    this.pipeCamera.position.set(0, 0.0, 5.8);

    this.pipeScene.add(new AmbientLight(0xffffff, 1.1));
    const pipeLight = new DirectionalLight(0xffffff, 1.0);
    pipeLight.position.set(2, 4, 5);
    this.pipeScene.add(pipeLight);

    const nodeGeo = new SphereGeometry(0.28, 28, 28);
    const pipeRingGeo = new TorusGeometry(0.31, 0.024, 12, 36);
    this.geometries.push(nodeGeo, pipeRingGeo);

    for (const nd of PIPELINE_NODE_DEFS) {
      const mat = new MeshPhysicalMaterial({
        color: new Color(TOKENS.pipeline.nodeBg),
        roughness: 0.12,
        metalness: 0.05,
        clearcoat: 1.0,
        clearcoatRoughness: 0.1,
        transparent: true,
        opacity: 0.94,
      });
      const ringMat = new MeshBasicMaterial({
        color: new Color(TOKENS.pipeline.nodeRing),
        transparent: true,
        opacity: 0.95,
      });
      this.materials.push(mat, ringMat);

      const mesh = new Mesh(nodeGeo, mat);
      mesh.position.copy(nd.pos);
      this.pipeScene.add(mesh);

      const ring = new Mesh(pipeRingGeo, ringMat);
      ring.position.copy(nd.pos);
      this.pipeScene.add(ring);

      this.pipeNodeMeshes.push({
        id: nd.id,
        key: nd.key,
        label: nd.label,
        mesh,
        ring,
        mat,
        ringMat,
        baseColor: nd.color,
      });
    }

    for (let i = 0; i < PIPELINE_NODE_DEFS.length - 1; i++) {
      const from = PIPELINE_NODE_DEFS[i].pos;
      const to = PIPELINE_NODE_DEFS[i + 1].pos;
      const lineGeo = new BufferGeometry();
      lineGeo.setAttribute("position", new Float32BufferAttribute([from.x, from.y, from.z, to.x, to.y, to.z], 3));
      this.geometries.push(lineGeo);
      const mat = new LineBasicMaterial({
        color: new Color(TOKENS.pipeline.accent),
        transparent: true,
        opacity: 0.55,
      });
      this.materials.push(mat);
      const line = new Line(lineGeo, mat);
      this.pipeScene.add(line);
      this.pipeEdges.push({ from, to, line, mat });
    }

    // Early exit amber arc from Vision (0) to Safety (2)
    const earlyGeo = new BufferGeometry();
    const vPos = PIPELINE_NODE_DEFS[0].pos;
    const sPos = PIPELINE_NODE_DEFS[2].pos;
    const earlyPts: number[] = [];
    for (let s = 0; s <= 16; s++) {
      const u = s / 16;
      const x = MathUtils.lerp(vPos.x, sPos.x, u);
      const y = vPos.y + Math.sin(u * Math.PI) * 0.58;
      earlyPts.push(x, y, 0.05);
    }
    earlyGeo.setAttribute("position", new Float32BufferAttribute(earlyPts, 3));
    this.geometries.push(earlyGeo);
    const earlyMat = new LineBasicMaterial({
      color: new Color(TOKENS.pipeline.earlyExit),
      transparent: true,
      opacity: 0.9,
    });
    this.materials.push(earlyMat);
    this.pipeEarlyExitLine = new Line(earlyGeo, earlyMat);
    this.pipeEarlyExitLine.visible = false;
    this.pipeScene.add(this.pipeEarlyExitLine);

    const pulseGeo = new SphereGeometry(0.075, 16, 16);
    this.geometries.push(pulseGeo);
    this.pipePulseMat = new MeshBasicMaterial({ color: new Color(TOKENS.pipeline.accent) });
    this.materials.push(this.pipePulseMat);
    this.pipePulseMesh = new Mesh(pulseGeo, this.pipePulseMat);
    this.pipePulseMesh.visible = false;
    this.pipeScene.add(this.pipePulseMesh);

    if (orbitTargetEl) {
      this.attachOrbitTarget(orbitTargetEl);
    }

    // ResizeObserver on container so canvas always matches exact clientWidth x clientHeight
    if (typeof ResizeObserver !== "undefined" && this.containerEl) {
      this.resizeObserver = new ResizeObserver(() => this.handleResize());
      this.resizeObserver.observe(this.containerEl);
    }
    window.addEventListener("resize", this.handleResize);
    window.addEventListener("pointermove", this.handlePointerMove, { passive: true });
    window.addEventListener("deviceorientation", this.handleDeviceOrientation, { passive: true });
    document.addEventListener("visibilitychange", this.handleVisibilityChange);

    this.startLoop();
  }

  public attachOrbitTarget(el: HTMLElement | null) {
    if (this.pipeControls) {
      this.pipeControls.dispose();
      this.pipeControls = null;
    }
    if (!el) return;
    const ctrl = new OrbitControls(this.pipeCamera, el);
    ctrl.enableDamping = true;
    ctrl.dampingFactor = 0.08;
    ctrl.enablePan = false;
    ctrl.minDistance = 3.8;
    ctrl.maxDistance = 9.5;
    ctrl.minPolarAngle = Math.PI * 0.22;
    ctrl.maxPolarAngle = Math.PI * 0.72;
    ctrl.minAzimuthAngle = -Math.PI * 0.4;
    ctrl.maxAzimuthAngle = Math.PI * 0.4;
    this.pipeControls = ctrl;
  }

  public setSlot(slot: SlotState | null) {
    this.activeSlot = slot;
    if (slot && slot.kind === "result-orb") {
      const u = getUrgencyTokens(slot.urgency, slot.isUncertain);
      this.orbMaterial.color.set(u.orb);
      this.orbMaterial.emissive.set(u.orbEmissive);
    }
    if (slot && slot.kind === "pipeline-graph") {
      this.pipeReplayStart = (performance.now() - this.startTime) / 1000;
    }
  }

  public replayPipeline() {
    this.pipeReplayStart = (performance.now() - this.startTime) / 1000;
    this.pipeCamera.position.set(0, 0.0, 5.8);
    this.pipeControls?.reset();
  }

  private handleResize = () => {
    if (this.disposed) return;
    const w = this.containerEl?.clientWidth || window.innerWidth;
    const h = this.containerEl?.clientHeight || window.innerHeight;
    if (w <= 0 || h <= 0) return;
    this.viewportWidth = w;
    this.viewportHeight = h;
    this.isMobile = w < 768;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, true);
    this.ambientCamera.aspect = w / Math.max(1, h);
    this.ambientCamera.updateProjectionMatrix();
  };

  private handlePointerMove = (e: PointerEvent) => {
    this.pointerX = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
    this.pointerY = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
  };

  private handleDeviceOrientation = (e: DeviceOrientationEvent) => {
    if (typeof e.gamma === "number" && typeof e.beta === "number") {
      this.tiltX = MathUtils.clamp(e.gamma / 45, -1, 1);
      this.tiltY = MathUtils.clamp((e.beta - 30) / 45, -1, 1);
    }
  };

  private handleVisibilityChange = () => {
    this.tabHidden = document.hidden;
    if (!this.tabHidden && !this.disposed && this.rafId === null) {
      this.lastFrameTime = performance.now();
      this.startLoop();
    }
  };

  private startLoop() {
    if (this.rafId !== null || this.disposed) return;
    const tick = (now: number) => {
      if (this.disposed) return;
      if (this.tabHidden) {
        this.rafId = null;
        return;
      }
      this.rafId = requestAnimationFrame(tick);

      // 30 fps cap on mobile
      const minDelta = this.isMobile ? 1000 / 30 : 1000 / 60;
      if (now - this.lastFrameTime < minDelta - 1) return;
      this.lastFrameTime = now;

      this.renderFrame((now - this.startTime) / 1000);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private renderFrame(elapsed: number) {
    const w = this.viewportWidth || this.containerEl?.clientWidth || window.innerWidth;
    const h = this.viewportHeight || this.containerEl?.clientHeight || window.innerHeight;
    if (w <= 0 || h <= 0) return;

    // 1. Render full-viewport ambient background spheres (unless pipeline view is fullscreen)
    this.renderer.setScissor(0, 0, w, h);
    this.renderer.setViewport(0, 0, w, h);
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.clear();

    for (const sp of this.ambientSpheres) {
      sp.mesh.position.y = sp.baseY + Math.sin(elapsed * sp.speed + sp.phase) * 0.45;
      sp.mesh.position.x = sp.baseX + Math.cos(elapsed * sp.speed * 0.7 + sp.phase) * 0.35;
    }
    this.renderer.render(this.ambientScene, this.ambientCamera);

    // 2. Render active slot if visible
    const slot = this.activeSlot;
    if (!slot || !slot.visible || slot.rect.width < 4 || slot.rect.height < 4) return;

    const { left, top, width, height } = slot.rect;
    // WebGL viewport origin is bottom-left
    const glY = h - top - height;
    this.renderer.setViewport(left, glY, width, height);
    this.renderer.setScissor(left, glY, width, height);

    const aspect = width / Math.max(1, height);

    if (slot.kind === "login-eye" || slot.kind === "capture-eye" || slot.kind === "analysing-eye") {
      this.eyeCamera.aspect = aspect;
      this.eyeCamera.updateProjectionMatrix();

      const px = this.pointerX || this.tiltX;
      const py = this.pointerY || this.tiltY;
      const targetRotY = elapsed * 0.35 + px * 0.42;
      const targetRotX = py * 0.28 + Math.sin(elapsed * 0.7) * 0.08;
      this.eyeGroup.rotation.y = MathUtils.lerp(this.eyeGroup.rotation.y, targetRotY, 0.12);
      this.eyeGroup.rotation.x = MathUtils.lerp(this.eyeGroup.rotation.x, targetRotX, 0.12);

      if (slot.kind === "analysing-eye") {
        this.scanRingMesh.visible = true;
        this.scanRingMesh.position.y = Math.sin(elapsed * 2.4) * 0.95;
        this.scanRingMesh.rotation.z = elapsed * 1.4;
      } else {
        this.scanRingMesh.visible = false;
      }

      this.renderer.clearDepth();
      this.renderer.render(this.eyeScene, this.eyeCamera);
    } else if (slot.kind === "result-orb") {
      this.orbCamera.aspect = aspect;
      this.orbCamera.updateProjectionMatrix();
      this.orbMesh.position.y = Math.sin(elapsed * 1.6) * 0.09;
      this.orbMesh.rotation.y = elapsed * 0.45;
      this.orbHaloMesh.position.y = this.orbMesh.position.y;
      this.orbHaloMesh.rotation.z = elapsed * 0.6;
      this.renderer.clearDepth();
      this.renderer.render(this.orbScene, this.orbCamera);
    } else if (slot.kind === "pipeline-graph") {
      this.pipeCamera.aspect = aspect;
      this.pipeCamera.updateProjectionMatrix();
      this.pipeControls?.update();

      const traceMap: Record<string, AgentTraceItem> = {};
      if (slot.trace) {
        for (const t of slot.trace) {
          traceMap[t.agent.toLowerCase().replace(/s$/, "")] = t;
        }
      }
      const hasEarlyExit = slot.trace?.some((t) => t.status === "early_exit") || slot.isUncertain || false;

      // Update white glass orb + teal outline ring states from real trace
      this.pipeNodeMeshes.forEach((n, idx) => {
        const tr = traceMap[n.id] || traceMap[n.key];
        const isSkipped = tr?.status === "skipped" || (hasEarlyExit && n.id === "guideline");
        const isEarly = tr?.status === "early_exit";

        n.ring.lookAt(this.pipeCamera.position);

        if (isSkipped) {
          n.mat.opacity = 0.45;
          n.ringMat.color.set(TOKENS.pipeline.skipped);
          n.ringMat.opacity = 0.45;
          n.mesh.scale.setScalar(0.84);
          n.ring.scale.setScalar(0.84);
        } else if (isEarly) {
          n.mat.opacity = 0.96;
          n.ringMat.color.set(TOKENS.pipeline.earlyExit);
          n.ringMat.opacity = 0.95;
          const pulseScale = 1.04 + Math.sin(elapsed * 3) * 0.03;
          n.mesh.scale.setScalar(pulseScale);
          n.ring.scale.setScalar(pulseScale);
        } else {
          n.mat.opacity = 0.95;
          n.ringMat.color.set(TOKENS.pipeline.nodeRing);
          n.ringMat.opacity = 0.92;
          const idleScale = 1.0 + Math.sin(elapsed * 1.8 + idx * 0.6) * 0.02;
          n.mesh.scale.setScalar(idleScale);
          n.ring.scale.setScalar(idleScale);
        }
      });

      if (this.pipeEarlyExitLine) {
        this.pipeEarlyExitLine.visible = hasEarlyExit;
      }

      // Animate light pulse along active edges on replay
      if (this.pipeEdges.length > 0 && slot.pipelineState !== "standby") {
        this.pipePulseMesh.visible = true;
        const totalCycle = this.pipeEdges.length;
        const replayElapsed = Math.max(0, elapsed - this.pipeReplayStart);
        const t = (replayElapsed * 1.15) % totalCycle;
        const edgeIdx = Math.floor(t);
        const frac = t - edgeIdx;
        const edge = this.pipeEdges[edgeIdx];
        this.pipePulseMesh.position.lerpVectors(edge.from, edge.to, frac);
        this.pipePulseMat.color.set(hasEarlyExit ? TOKENS.pipeline.earlyExit : TOKENS.pipeline.accent);
      } else {
        this.pipePulseMesh.visible = false;
      }

      this.renderer.setClearColor(new Color(TOKENS.pipeline.stage), 1);
      this.renderer.clear(true, true, false);
      this.renderer.render(this.pipeScene, this.pipeCamera);

      // Project 3D node positions to 2D slot coordinates for HTML label overlays
      if (this.onProjectNodes) {
        const projected: ProjectedNode2D[] = this.pipeNodeMeshes.map((n) => {
          const v = n.mesh.position.clone().project(this.pipeCamera);
          const tr = traceMap[n.id] || traceMap[n.key];
          return {
            id: n.id,
            label: n.label,
            x: ((v.x + 1) / 2) * width,
            y: ((-v.y + 1) / 2) * height,
            status: tr?.status || (slot.pipelineState === "running" ? "running" : "standby"),
            duration_ms: tr?.duration_ms,
          };
        });
        this.onProjectNodes(projected);
      }
    }
  }

  public dispose() {
    this.disposed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    window.removeEventListener("resize", this.handleResize);
    window.removeEventListener("pointermove", this.handlePointerMove);
    window.removeEventListener("deviceorientation", this.handleDeviceOrientation);
    document.removeEventListener("visibilitychange", this.handleVisibilityChange);

    this.pipeControls?.dispose();
    this.retinaTexture.dispose();
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.renderer.dispose();
  }
}
