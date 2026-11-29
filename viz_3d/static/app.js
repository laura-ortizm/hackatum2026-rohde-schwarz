const $ = (id) => document.getElementById(id)

const state = {
  catalog: [],
  scene: null,
  tracks: [],
  playing: false,
  speed: 1,
  loop: true,
  frame: 0,
  cameraMode: "orbit",
  showTracks: false,
  showCrosshair: false,
  showGt: true,
  showError: false,
  showTrail: true,
  showFrustum: true,
  showCloud: true,
  showBody: false,
  sweep: false,
  pointSize: 0.01,
  job: null,
}

const video = $("video")
const overlay = $("overlay")
const ctx = overlay.getContext("2d")
const viewCanvas = $("view3d")

const renderer = new THREE.WebGLRenderer({ canvas: viewCanvas, antialias: true, alpha: true })
renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2))
renderer.setClearColor(0x000000, 0)
renderer.outputColorSpace = THREE.LinearSRGBColorSpace
renderer.toneMapping = THREE.NoToneMapping
renderer.shadowMap.enabled = true
renderer.shadowMap.type = THREE.PCFSoftShadowMap

const world = new THREE.Scene()
world.fog = new THREE.Fog(0x161c28, 3.6, 8.5)
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 40)
camera.up.set(0, 1, 0)
world.add(new THREE.HemisphereLight(0xd7e2f2, 0x1a140f, 0.55))
const keyLight = new THREE.DirectionalLight(0xffe2c4, 1.35)
keyLight.position.set(2.6, 4.4, 1.8)
keyLight.castShadow = true
keyLight.shadow.mapSize.set(1024, 1024)
keyLight.shadow.camera.near = 0.4
keyLight.shadow.camera.far = 12
keyLight.shadow.camera.left = -2.6
keyLight.shadow.camera.right = 2.6
keyLight.shadow.camera.top = 2.6
keyLight.shadow.camera.bottom = -2.6
keyLight.shadow.bias = -0.0006
keyLight.shadow.normalBias = 0.02
world.add(keyLight)
const rimLight = new THREE.DirectionalLight(0x9ecbff, 0.72)
rimLight.position.set(-2.4, 2.6, -2.8)
world.add(rimLight)
const fillLight = new THREE.DirectionalLight(0xc5d4ea, 0.28)
fillLight.position.set(-1.4, 1.6, 2.6)
world.add(fillLight)

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(3.4, 72),
  new THREE.MeshStandardMaterial({ color: 0x141a24, roughness: 0.96, metalness: 0 }),
)
floor.rotation.x = -Math.PI / 2
floor.receiveShadow = true
world.add(floor)
const studioGrid = new THREE.GridHelper(4.8, 24, 0x2a3548, 0x1c2636)
studioGrid.position.y = 0.002
;[].concat(studioGrid.material).forEach((material) => {
  material.transparent = true
  material.opacity = 0.22
})
world.add(studioGrid)

const orbit = { target: new THREE.Vector3(0, 0.2, 0), theta: Math.PI * 0.82, phi: 1.12, radius: 1.5 }
const followPos = new THREE.Vector3()
const scratch = {
  qa: new THREE.Quaternion(),
  qb: new THREE.Quaternion(),
  qm: new THREE.Quaternion(),
  forward: new THREE.Vector3(),
  look: new THREE.Vector3(),
  desired: new THREE.Vector3(),
}

let content = new THREE.Group()
world.add(content)
let pointsMaterial = null
let cloudMesh = null
let trailMesh = null
let paddle = null
let mannequin = null
let pointSprite = null

function applyOrbit() {
  const sinPhi = Math.sin(orbit.phi)
  camera.up.set(0, 1, 0)
  camera.position.set(
    orbit.target.x + orbit.radius * sinPhi * Math.sin(orbit.theta),
    orbit.target.y + orbit.radius * Math.cos(orbit.phi),
    orbit.target.z + orbit.radius * sinPhi * Math.cos(orbit.theta),
  )
  camera.lookAt(orbit.target)
}

function captureOrbit() {
  const offset = camera.position.clone().sub(orbit.target)
  orbit.radius = Math.max(0.15, offset.length())
  orbit.phi = Math.acos(THREE.MathUtils.clamp(offset.y / orbit.radius, -1, 1))
  orbit.theta = Math.atan2(offset.x, offset.z)
}

applyOrbit()

function antennaTexture() {
  const canvas = document.createElement("canvas")
  canvas.width = 256
  canvas.height = 256
  const g = canvas.getContext("2d")
  g.fillStyle = "#12161e"
  g.fillRect(0, 0, 256, 256)
  g.strokeStyle = "#8ea6c4"
  g.lineWidth = 1
  for (let i = 12; i < 256; i += 16) {
    g.beginPath()
    g.moveTo(i, 10)
    g.lineTo(i, 246)
    g.stroke()
    g.beginPath()
    g.moveTo(10, i)
    g.lineTo(246, i)
    g.stroke()
  }
  g.fillStyle = "#e7f2ff"
  for (let y = 20; y < 246; y += 16) {
    for (let x = 20; x < 246; x += 16) g.fillRect(x - 1, y - 1, 2, 2)
  }
  const texture = new THREE.CanvasTexture(canvas)
  texture.anisotropy = 8
  texture.colorSpace = THREE.LinearSRGBColorSpace
  return texture
}

function buildPaddle(scene) {
  const group = new THREE.Group()
  const baseline = scene.baseline || 0.05
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x12151c, roughness: 0.82, metalness: 0.12 })
  const edgeMat = new THREE.LineBasicMaterial({ color: 0x3dd6ff })
  const panelGeo = new THREE.BoxGeometry(0.26, 0.16, 0.012)
  const panel = new THREE.Mesh(panelGeo, bodyMat)
  panel.position.set(baseline * 0.5, 0.03, -0.012)
  panel.add(new THREE.LineSegments(new THREE.EdgesGeometry(panelGeo), edgeMat))
  group.add(panel)

  const face = new THREE.Mesh(
    new THREE.PlaneGeometry(0.24, 0.14),
    new THREE.MeshStandardMaterial({ map: antennaTexture(), roughness: 0.28, metalness: 0.82 }),
  )
  face.position.set(baseline * 0.5, 0.03, -0.0056)
  group.add(face)

  const handle = new THREE.Mesh(
    new THREE.CylinderGeometry(0.012, 0.015, 0.18, 20),
    new THREE.MeshStandardMaterial({ color: 0x2a303b, roughness: 0.55, metalness: 0.35 }),
  )
  handle.position.set(baseline * 0.5, 0.2, -0.014)
  group.add(handle)
  const grip = new THREE.Mesh(
    new THREE.CylinderGeometry(0.016, 0.016, 0.07, 16),
    new THREE.MeshStandardMaterial({ color: 0x101318, roughness: 0.9, metalness: 0.05 }),
  )
  grip.position.set(baseline * 0.5, 0.23, -0.014)
  group.add(grip)

  const lensGeo = new THREE.CylinderGeometry(0.009, 0.009, 0.012, 20)
  const lensMat = new THREE.MeshStandardMaterial({ color: 0x07080c, roughness: 0.3, metalness: 0.7 })
  const glassMat = new THREE.MeshBasicMaterial({ color: 0xb7e9ff })
  ;[[0, -0.02], [baseline, -0.02]].forEach(([x, y]) => {
    const lens = new THREE.Mesh(lensGeo, lensMat)
    lens.rotation.x = Math.PI / 2
    lens.position.set(x, y, 0.004)
    const glass = new THREE.Mesh(new THREE.CircleGeometry(0.006, 20), glassMat)
    glass.position.set(x, y, 0.0105)
    group.add(lens, glass)
  })

  const depth = 0.22
  const x = (scene.width / 2) * depth / scene.fx
  const y = (scene.height / 2) * depth / scene.fy
  const corners = [
    new THREE.Vector3(x, -y, depth),
    new THREE.Vector3(x, y, depth),
    new THREE.Vector3(-x, y, depth),
    new THREE.Vector3(-x, -y, depth),
  ]
  const origin = new THREE.Vector3()
  const faces = []
  for (let i = 0; i < 4; i += 1) {
    const a = corners[i]
    const b = corners[(i + 1) % 4]
    faces.push(origin.x, origin.y, origin.z, a.x, a.y, a.z, b.x, b.y, b.z)
  }
  faces.push(
    corners[0].x, corners[0].y, corners[0].z,
    corners[3].x, corners[3].y, corners[3].z,
    corners[2].x, corners[2].y, corners[2].z,
    corners[0].x, corners[0].y, corners[0].z,
    corners[2].x, corners[2].y, corners[2].z,
    corners[1].x, corners[1].y, corners[1].z,
  )
  const frustum = new THREE.Mesh(
    new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(faces, 3)),
    new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false }),
  )
  const lines = []
  corners.forEach((corner) => lines.push(origin.clone(), corner.clone()))
  corners.forEach((corner, index) => lines.push(corner.clone(), corners[(index + 1) % 4].clone()))
  const frustumLine = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(lines),
    new THREE.LineBasicMaterial({ color: 0x7dd3ea, transparent: true, opacity: 0.35 }),
  )
  frustum.name = "frustum"
  frustumLine.name = "frustum"
  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.006, 12, 10),
    new THREE.MeshBasicMaterial({ color: 0x22d3ee }),
  )
  led.position.set(baseline * 0.5 + 0.1, -0.03, -0.004)
  panel.castShadow = true
  handle.castShadow = true
  group.add(frustum, frustumLine, led)
  return group
}

function circleSprite() {
  if (pointSprite) return pointSprite
  const canvas = document.createElement("canvas")
  canvas.width = 64
  canvas.height = 64
  const pen = canvas.getContext("2d")
  const gradient = pen.createRadialGradient(32, 32, 0, 32, 32, 32)
  gradient.addColorStop(0, "rgba(255,255,255,1)")
  gradient.addColorStop(0.42, "rgba(255,255,255,1)")
  gradient.addColorStop(0.62, "rgba(255,255,255,0.15)")
  gradient.addColorStop(1, "rgba(255,255,255,0)")
  pen.fillStyle = gradient
  pen.fillRect(0, 0, 64, 64)
  pointSprite = new THREE.CanvasTexture(canvas)
  pointSprite.colorSpace = THREE.LinearSRGBColorSpace
  return pointSprite
}

function buildMannequin() {
  const clay = new THREE.MeshStandardMaterial({ color: 0xb9b3a9, roughness: 0.78, metalness: 0.04 })
  const joint = new THREE.MeshStandardMaterial({ color: 0x4b505a, roughness: 0.62, metalness: 0.08 })
  const group = new THREE.Group()
  const add = (geometry, material, x, y, z) => {
    const mesh = new THREE.Mesh(geometry, material)
    mesh.position.set(x, y, z)
    mesh.castShadow = true
    group.add(mesh)
    return mesh
  }
  const foot = new THREE.BoxGeometry(0.09, 0.04, 0.22)
  const calf = new THREE.CylinderGeometry(0.05, 0.045, 0.36, 18)
  const knee = new THREE.SphereGeometry(0.055, 18, 14)
  const thigh = new THREE.CylinderGeometry(0.07, 0.058, 0.38, 18)
  ;[-1, 1].forEach((side) => {
    const x = side * 0.1
    add(foot, clay, x, 0.02, 0.04)
    add(calf, clay, x, 0.24, 0)
    add(knee, joint, x, 0.46, 0)
    add(thigh, clay, x, 0.68, 0)
  })
  const pelvis = add(new THREE.SphereGeometry(0.12, 24, 16), clay, 0, 0.94, 0)
  pelvis.scale.set(1.35, 0.72, 0.9)
  add(new THREE.CylinderGeometry(0.1, 0.12, 0.12, 20), clay, 0, 1.06, 0)
  const chest = add(new THREE.SphereGeometry(0.16, 28, 18), clay, 0, 1.28, 0)
  chest.scale.set(1.15, 0.92, 0.72)
  add(new THREE.CylinderGeometry(0.045, 0.05, 0.06, 16), joint, 0, 1.46, 0)
  add(new THREE.SphereGeometry(0.115, 28, 20), clay, 0, 1.6, 0)
  const upper = new THREE.CylinderGeometry(0.04, 0.036, 0.26, 16)
  const fore = new THREE.CylinderGeometry(0.034, 0.03, 0.24, 16)
  ;[-1, 1].forEach((side) => {
    const x = side * 0.24
    add(new THREE.SphereGeometry(0.05, 16, 12), joint, x, 1.4, 0)
    add(upper, clay, x, 1.24, 0)
    add(new THREE.SphereGeometry(0.04, 14, 12), joint, x, 1.08, 0)
    add(fore, clay, x, 0.94, 0)
    add(new THREE.SphereGeometry(0.038, 14, 12), clay, x, 0.8, 0.01)
  })
  group.visible = state.showBody
  return group
}

function alignMannequin(group, positions, scene) {
  const center0 = scene.centroid || [0, 0.4, 0]
  const count = positions.count
  const array = positions.array
  let sx = 0
  let sy = 0
  let sz = 0
  let n = 0
  let minY = Infinity
  let maxY = -Infinity
  const reach = 0.38
  for (let i = 0; i < count; i += 1) {
    const x = array[i * 3]
    const y = array[i * 3 + 1]
    const z = array[i * 3 + 2]
    const dx = x - center0[0]
    const dz = z - center0[2]
    if (dx * dx + dz * dz > reach * reach) continue
    sx += x
    sy += y
    sz += z
    n += 1
    if (y < minY) minY = y
    if (y > maxY) maxY = y
  }
  const center = n > 80 ? [sx / n, sy / n, sz / n] : center0
  const chest = 1.28
  group.scale.setScalar(1)
  group.position.set(center[0], Math.max(0, center[1] - chest), center[2])
  const camera0 = scene.position[0]
  const faceX = camera0[0] - center[0]
  const faceZ = camera0[2] - center[2]
  // Chest points away from the sensor so the scanned side (usually the back) faces the camera.
  const towardCamera = Math.hypot(faceX, faceZ) > 0.05 ? Math.atan2(faceX, faceZ) : 0
  group.rotation.y = towardCamera + Math.PI
}

function clearContent() {
  world.remove(content)
  content.traverse((object) => {
    if (object.geometry) object.geometry.dispose()
    if (object.material) {
      const materials = [].concat(object.material)
      materials.forEach((material) => {
        if (material.map) {
          if (material.map === pointSprite) pointSprite = null
          material.map.dispose()
        }
        material.dispose()
      })
    }
  })
  content = new THREE.Group()
  world.add(content)
  pointsMaterial = null
  cloudMesh = null
  trailMesh = null
  paddle = null
  mannequin = null
}

function loadCloud(buffer, scene) {
  const view = new DataView(buffer)
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))
  if (magic !== "VPC1") throw new Error("Unexpected point cloud")
  const count = view.getUint32(4, true)
  const positionOffset = view.getUint32(8, true)
  const colorOffset = view.getUint32(12, true)
  const timeOffset = view.getUint32(16, true)
  const rawColor = new Uint8Array(buffer, colorOffset, count * 3)
  const color = new Float32Array(count * 3)
  for (let i = 0; i < color.length; i += 1) color[i] = rawColor[i] / 255
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buffer.slice(positionOffset, positionOffset + count * 12)), 3))
  geometry.setAttribute("color", new THREE.BufferAttribute(color, 3))
  geometry.setAttribute("aTime", new THREE.BufferAttribute(new Float32Array(buffer.slice(timeOffset, timeOffset + count * 4)), 1))
  const material = new THREE.PointsMaterial({
    size: state.pointSize,
    vertexColors: true,
    sizeAttenuation: true,
    map: circleSprite(),
    alphaTest: 0.5,
    transparent: true,
  })
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = { value: 0 }
    shader.uniforms.uSweep = { value: state.sweep ? 1 : 0 }
    shader.vertexShader = `attribute float aTime;\nvarying float vKeep;\nuniform float uTime;\nuniform float uSweep;\n${shader.vertexShader}`
    shader.vertexShader = shader.vertexShader.replace(
      "#include <begin_vertex>",
      "#include <begin_vertex>\nvKeep = (uSweep < 0.5 || aTime <= uTime) ? 1.0 : 0.0;",
    )
    shader.fragmentShader = `varying float vKeep;\n${shader.fragmentShader}`
    shader.vertexShader = shader.vertexShader.replace(
      "if ( isPerspective ) gl_PointSize *= ( scale / - mvPosition.z );",
      "if ( isPerspective ) gl_PointSize *= ( scale / - mvPosition.z );\ngl_PointSize = max(gl_PointSize, 2.0);",
    )
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <clipping_planes_fragment>",
      "#include <clipping_planes_fragment>\nif (vKeep < 0.5) discard;",
    )
    material.userData.shader = shader
  }
  const cloud = new THREE.Points(geometry, material)
  cloud.name = "cloud"
  cloud.frustumCulled = false
  cloud.visible = state.showCloud
  content.add(cloud)
  pointsMaterial = material
  cloudMesh = cloud
  return geometry.getAttribute("position")
}

function addTrajectory(scene) {
  if (scene.position.length > 3) {
    try {
      const curve = new THREE.CatmullRomCurve3(
        scene.position.map((point) => new THREE.Vector3(point[0], point[1], point[2])),
        false,
        "centripetal",
        0.15,
      )
      const tube = new THREE.TubeGeometry(curve, Math.min(scene.position.length, 600), 0.0025, 6, false)
      trailMesh = new THREE.Mesh(tube, new THREE.MeshStandardMaterial({
        color: 0x22d3ee,
        emissive: 0x22d3ee,
        emissiveIntensity: 0.7,
        roughness: 0.35,
        metalness: 0.08,
      }))
      trailMesh.name = "trail"
      content.add(trailMesh)
    } catch (error) {
      console.warn("Trail tube skipped", error)
    }
  }

  if (scene.gt_position) {
    const gtGeom = new THREE.BufferGeometry()
    gtGeom.setAttribute("position", new THREE.Float32BufferAttribute(scene.gt_position.flat(), 3))
    const gt = new THREE.Line(gtGeom, new THREE.LineDashedMaterial({
      color: 0xf59e0b, dashSize: 0.02, gapSize: 0.012, transparent: true, opacity: 0.95,
    }))
    gt.computeLineDistances()
    gt.name = "gt"
    content.add(gt)
  }
}

function frameScene(scene) {
  const center = scene.centroid || [0, 0.9, 0]
  orbit.target.set(center[0], 0.95, center[2])
  orbit.radius = 3.15
  orbit.theta = Math.PI * 0.72
  orbit.phi = 1.16
  state.cameraMode = "orbit"
  document.querySelectorAll("[data-cam]").forEach((button) => button.classList.toggle("on", button.dataset.cam === "orbit"))
  applyOrbit()
}

function parseTracks(buffer, frameCount) {
  const view = new DataView(buffer)
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))
  if (magic !== "TRK1") return Array.from({ length: frameCount }, () => [])
  const count = view.getUint32(4, true)
  const frames = Array.from({ length: frameCount }, () => [])
  let offset = 16
  for (let i = 0; i < count; i += 1) {
    const frame = view.getInt32(offset, true)
    const packed = view.getUint32(offset + 4, true)
    const u = view.getFloat32(offset + 8, true)
    const v = view.getFloat32(offset + 12, true)
    offset += 16
    if (frame < 0 || frame >= frameCount) continue
    const relaxed = packed >= 0x80000000
    frames[frame].push({ id: relaxed ? packed - 0x80000000 : packed, u, v, relaxed })
  }
  const last = new Map()
  frames.forEach((observations, frame) => {
    observations.forEach((obs) => {
      const prev = last.get(obs.id)
      if (prev && frame - prev.frame > 0 && frame - prev.frame <= 6) {
        obs.pu = prev.u
        obs.pv = prev.v
      }
      last.set(obs.id, { frame, u: obs.u, v: obs.v })
    })
  })
  return frames
}

async function loadSequence(id) {
  $("metric").textContent = `Loading ${id}…`
  $("play").classList.remove("playing")
  const stamp = Date.now()
  const [sceneRes, cloudRes, trackRes] = await Promise.all([
    fetch(`/api/sequence/${id}/data?t=${stamp}`),
    fetch(`/api/sequence/${id}/cloud?t=${stamp}`),
    fetch(`/api/sequence/${id}/tracks?t=${stamp}`),
  ])
  if (!sceneRes.ok) throw new Error(`${id} is not cached yet`)
  const scene = await sceneRes.json()
  clearContent()
  const cloudPositions = loadCloud(await cloudRes.arrayBuffer(), scene)
  state.tracks = trackRes.ok ? parseTracks(await trackRes.arrayBuffer(), scene.frames) : []
  addTrajectory(scene)
  paddle = buildPaddle(scene)
  content.add(paddle)
  mannequin = buildMannequin()
  alignMannequin(mannequin, cloudPositions, scene)
  content.add(mannequin)
  state.scene = scene
  state.frame = 0
  state.playing = false
  video.pause()
  video.src = `/api/sequence/${id}/video?t=${stamp}`
  video.playbackRate = state.speed
  video.loop = state.loop
  $("scrub").max = String(scene.frames - 1)
  $("scrub").value = "0"
  $("tog-gt").disabled = !scene.has_gt
  $("metric").textContent = scene.mean_pos_mm == null
    ? ""
    : `${scene.mean_pos_mm.toFixed(2)} mm · ${scene.mean_ori_deg.toFixed(2)}°`
  frameScene(scene)
  seek(0, true)
}

function sample() {
  const scene = state.scene
  if (!scene) return null
  const exact = state.playing && video.readyState >= 2
    ? Math.max(0, Math.min(scene.frames - 1, video.currentTime * scene.fps))
    : state.frame
  const i0 = Math.floor(exact)
  const i1 = Math.min(scene.frames - 1, i0 + 1)
  return { exact, i0, i1, u: exact - i0 }
}

function mixPose(i0, i1, u) {
  const scene = state.scene
  const a = scene.position[i0]
  const b = scene.position[i1]
  scratch.qa.set(...scene.quaternion[i0])
  scratch.qb.set(...scene.quaternion[i1])
  if (scratch.qa.dot(scratch.qb) < 0) scratch.qb.set(-scratch.qb.x, -scratch.qb.y, -scratch.qb.z, -scratch.qb.w)
  scratch.qm.copy(scratch.qa).slerp(scratch.qb, u)
  return {
    position: [a[0] * (1 - u) + b[0] * u, a[1] * (1 - u) + b[1] * u, a[2] * (1 - u) + b[2] * u],
    quaternion: scratch.qm,
  }
}

function applyPose(sampleNow) {
  if (!paddle || !state.scene) return
  const pose = mixPose(sampleNow.i0, sampleNow.i1, sampleNow.u)
  paddle.position.set(pose.position[0], pose.position[1], pose.position[2])
  paddle.quaternion.copy(pose.quaternion)
  paddle.visible = true
  paddle.traverse((object) => {
    if (object.name === "frustum") object.visible = state.showFrustum
  })
  content.children.forEach((object) => {
    if (object.name === "trail") object.visible = state.showTrail
    if (object.name === "gt") object.visible = state.showGt && !!state.scene.has_gt
  })
  if (pointsMaterial && pointsMaterial.userData.shader) {
    const t0 = state.scene.time_s[sampleNow.i0]
    const t1 = state.scene.time_s[sampleNow.i1]
    pointsMaterial.userData.shader.uniforms.uTime.value = t0 * (1 - sampleNow.u) + t1 * sampleNow.u
    pointsMaterial.userData.shader.uniforms.uSweep.value = state.sweep ? 1 : 0
  }
  if (cloudMesh) cloudMesh.visible = state.showCloud
  if (mannequin) mannequin.visible = state.showBody
}

function updateHud(sampleNow) {
  const scene = state.scene
  const i = sampleNow.i0
  $("hud-frame").textContent = `${i} / ${scene.frames - 1}`
  $("hud-ang").textContent = `${scene.ang_deg_s[i].toFixed(1)} °/s`
  $("hud-pos").textContent = scene.has_gt ? `${scene.pos_err_mm[i].toFixed(2)} mm` : ""
  const total = scene.time_s[scene.frames - 1] || 0
  $("clock").textContent = `${scene.time_s[i].toFixed(1)} / ${total.toFixed(1)}`
  if (document.activeElement !== $("scrub")) $("scrub").value = String(i)
}

function videoRect() {
  const bounds = video.getBoundingClientRect()
  const host = overlay.getBoundingClientRect()
  const vw = video.videoWidth || (state.scene && state.scene.width) || 960
  const vh = video.videoHeight || (state.scene && state.scene.height) || 600
  const scale = Math.min(bounds.width / vw, bounds.height / vh)
  const width = vw * scale
  const height = vh * scale
  return {
    x: bounds.left - host.left + (bounds.width - width) / 2,
    y: bounds.top - host.top + (bounds.height - height) / 2,
    width,
    height,
    scale,
  }
}

function drawOverlay(sampleNow) {
  const pane = $("pov-pane")
  const width = pane.clientWidth
  const height = pane.clientHeight
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width
    overlay.height = height
  }
  ctx.clearRect(0, 0, width, height)
  if (!state.scene) return
  const rect = videoRect()
  const scene = state.scene
  if (state.showCrosshair) {
    const cx = rect.x + scene.cx * rect.scale
    const cy = rect.y + scene.cy * rect.scale
    ctx.strokeStyle = "rgba(255,255,255,0.7)"
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(cx - 8, cy)
    ctx.lineTo(cx + 8, cy)
    ctx.moveTo(cx, cy - 8)
    ctx.lineTo(cx, cy + 8)
    ctx.stroke()
  }
  if (!state.showTracks || !state.tracks.length) return
  const observations = state.tracks[sampleNow.i0] || []
  ctx.lineWidth = 1
  observations.forEach((obs) => {
    const x = rect.x + obs.u * rect.scale
    const y = rect.y + obs.v * rect.scale
    ctx.strokeStyle = obs.relaxed ? "#ffb020" : "#3ee0a2"
    ctx.fillStyle = ctx.strokeStyle
    if (obs.pu != null) {
      ctx.globalAlpha = 0.7
      ctx.beginPath()
      ctx.moveTo(rect.x + obs.pu * rect.scale, rect.y + obs.pv * rect.scale)
      ctx.lineTo(x, y)
      ctx.stroke()
    }
    ctx.globalAlpha = 0.95
    ctx.beginPath()
    ctx.arc(x, y, obs.relaxed ? 2.2 : 1.7, 0, Math.PI * 2)
    ctx.fill()
  })
  ctx.globalAlpha = 1
}

function resize() {
  const pane = $("view-pane")
  const width = pane.clientWidth
  const height = pane.clientHeight
  renderer.setSize(width, height, false)
  camera.aspect = width / Math.max(1, height)
  camera.updateProjectionMatrix()
}

function animate() {
  requestAnimationFrame(animate)
  const now = sample()
  if (now) {
    applyPose(now)
    updateHud(now)
    drawOverlay(now)
    if (state.playing) state.frame = now.i0
    if (state.cameraMode === "follow" && paddle) {
      scratch.forward.set(0, 0, 1).applyQuaternion(paddle.quaternion)
      scratch.desired.copy(paddle.position).addScaledVector(scratch.forward, -0.62)
      scratch.desired.y += 0.28
      followPos.lerp(scratch.desired, 0.08)
      scratch.look.copy(paddle.position).addScaledVector(scratch.forward, 0.4)
      camera.up.set(0, 1, 0)
      camera.position.copy(followPos)
      camera.lookAt(scratch.look)
    }
  }
  renderer.render(world, camera)
}
resize()
animate()
window.addEventListener("resize", resize)

function seek(frame, pause) {
  if (!state.scene) return
  frame = Math.max(0, Math.min(state.scene.frames - 1, frame | 0))
  state.frame = frame
  if (pause) {
    video.pause()
    state.playing = false
    $("play").classList.remove("playing")
    $("play").setAttribute("aria-label", "Play")
  }
  const target = (frame + 0.15) / state.scene.fps
  if (Number.isFinite(video.duration) && Math.abs(video.currentTime - target) > 0.01) video.currentTime = target
  $("scrub").value = String(frame)
}

function togglePlay() {
  if (!state.scene) return
  if (state.playing) {
    video.pause()
    state.playing = false
    state.frame = sample().i0
    $("play").classList.remove("playing")
    $("play").setAttribute("aria-label", "Play")
    return
  }
  video.playbackRate = state.speed
  video.loop = state.loop
  video.play()
  state.playing = true
  $("play").classList.add("playing")
  $("play").setAttribute("aria-label", "Pause")
}

$("play").addEventListener("click", togglePlay)
$("scrub").addEventListener("input", () => seek(Number($("scrub").value), true))
const speedCycle = [1, 2, 0.5]
$("speed").addEventListener("click", () => {
  const index = speedCycle.indexOf(state.speed)
  state.speed = speedCycle[(index + 1) % speedCycle.length]
  video.playbackRate = state.speed
  $("speed").textContent = `${state.speed}×`
})
document.addEventListener("keydown", (event) => {
  const tag = event.target.tagName
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return
  if (event.code === "Space") {
    event.preventDefault()
    togglePlay()
  } else if (event.code === "ArrowLeft") {
    event.preventDefault()
    seek(state.frame - 1, true)
  } else if (event.code === "ArrowRight") {
    event.preventDefault()
    seek(state.frame + 1, true)
  }
})

function bindChip(id, key) {
  $(id).addEventListener("click", () => {
    state[key] = !state[key]
    $(id).classList.toggle("on", state[key])
  })
}
bindChip("tog-tracks", "showTracks")
bindChip("tog-gt", "showGt")
bindChip("tog-trail", "showTrail")
bindChip("tog-frustum", "showFrustum")
bindChip("tog-cloud", "showCloud")
bindChip("tog-body", "showBody")
$("sweep").addEventListener("click", () => {
  state.sweep = !state.sweep
  $("sweep").textContent = state.sweep ? "Live sweep" : "Full scan"
  $("sweep").classList.toggle("on", state.sweep)
})
$("point-size").addEventListener("input", () => {
  state.pointSize = Number($("point-size").value)
  if (pointsMaterial) pointsMaterial.size = state.pointSize
})

document.querySelector(".cam-bar").addEventListener("click", (event) => {
  const button = event.target.closest("button")
  if (!button || !state.scene) return
  const mode = button.dataset.cam
  document.querySelectorAll("[data-cam]").forEach((item) => item.classList.toggle("on", item === button))
  const span = orbit.radius
  if (mode === "orbit") {
    state.cameraMode = "orbit"
    frameScene(state.scene)
    return
  }
  state.cameraMode = mode
  camera.up.set(0, 1, 0)
  if (mode === "top") {
    camera.up.set(0, 0, -1)
    camera.position.set(orbit.target.x, orbit.target.y + span, orbit.target.z + 0.001)
  } else if (mode === "front") {
    camera.position.set(orbit.target.x, orbit.target.y + span * 0.25, orbit.target.z + span)
  } else if (mode === "side") {
    camera.position.set(orbit.target.x + span, orbit.target.y + span * 0.25, orbit.target.z)
  } else if (mode === "follow") {
    followPos.copy(camera.position)
  }
  if (mode !== "follow") camera.lookAt(orbit.target)
})

let dragging = false
let dragButton = 0
let dragX = 0
let dragY = 0
viewCanvas.addEventListener("pointerdown", (event) => {
  if (state.cameraMode !== "orbit") return
  dragging = true
  dragButton = event.button
  dragX = event.clientX
  dragY = event.clientY
  viewCanvas.setPointerCapture(event.pointerId)
})
viewCanvas.addEventListener("pointermove", (event) => {
  if (!dragging || state.cameraMode !== "orbit") return
  const dx = event.clientX - dragX
  const dy = event.clientY - dragY
  dragX = event.clientX
  dragY = event.clientY
  if (dragButton === 2 || event.shiftKey) {
    const offset = camera.position.clone().sub(orbit.target)
    const right = new THREE.Vector3().crossVectors(camera.up, offset).normalize()
    const up = camera.up.clone().normalize()
    const scale = orbit.radius * 0.0015
    orbit.target.addScaledVector(right, -dx * scale)
    orbit.target.addScaledVector(up, dy * scale)
  } else {
    orbit.theta -= dx * 0.005
    orbit.phi = THREE.MathUtils.clamp(orbit.phi + dy * 0.005, 0.12, Math.PI - 0.12)
  }
  applyOrbit()
})
viewCanvas.addEventListener("pointerup", () => { dragging = false })
viewCanvas.addEventListener("contextmenu", (event) => event.preventDefault())
viewCanvas.addEventListener("wheel", (event) => {
  if (state.cameraMode !== "orbit") return
  event.preventDefault()
  orbit.radius = THREE.MathUtils.clamp(orbit.radius * (event.deltaY > 0 ? 1.08 : 0.92), 0.15, 12)
  applyOrbit()
}, { passive: false })

const splitter = $("splitter")
let splitDrag = false
splitter.addEventListener("pointerdown", (event) => {
  splitDrag = true
  splitter.setPointerCapture(event.pointerId)
})
window.addEventListener("pointermove", (event) => {
  if (!splitDrag) return
  const bounds = $("stage").getBoundingClientRect()
  const width = Math.max(240, Math.min(bounds.width - 250, event.clientX - bounds.left))
  $("pov-pane").style.flex = `0 0 ${width}px`
  resize()
})
window.addEventListener("pointerup", () => { splitDrag = false })

async function refreshCatalog(selectId) {
  const response = await fetch("/api/sequences")
  const payload = await response.json()
  state.catalog = payload.sequences
  const select = $("sequence")
  select.innerHTML = ""
  payload.sequences.forEach((item) => {
    const option = document.createElement("option")
    option.value = item.id
    option.textContent = item.cached ? item.id : `${item.id} · build`
    select.appendChild(option)
  })
  if (selectId) select.value = selectId
  fillMethods()
}

function fillMethods() {
  const item = state.catalog.find((entry) => entry.id === $("sequence").value)
  const select = $("method")
  select.innerHTML = ""
  const auto = document.createElement("option")
  auto.value = "auto"
  auto.textContent = item && item.has_gt ? "Auto · best vs ground truth" : "Auto · team default"
  select.appendChild(auto)
  if (!item) return
  item.methods.forEach((method) => {
    const option = document.createElement("option")
    option.value = method
    option.textContent = method === item.cached_method ? `${method} · cached` : method
    select.appendChild(option)
  })
}

$("sequence").addEventListener("change", () => {
  fillMethods()
  loadCurrent().catch((error) => { $("metric").textContent = error?.message || "The request failed." })
})

function closePops() {
  document.querySelectorAll(".popover").forEach((pop) => { pop.hidden = true })
}
function togglePop(button, pop) {
  const willOpen = pop.hidden
  closePops()
  pop.hidden = !willOpen
}
$("gear").addEventListener("click", (event) => {
  event.stopPropagation()
  togglePop($("gear"), $("gear-pop"))
})
$("layers").addEventListener("click", (event) => {
  event.stopPropagation()
  togglePop($("layers"), $("layers-pop"))
})
document.querySelectorAll(".popover").forEach((pop) => {
  pop.addEventListener("click", (event) => event.stopPropagation())
})
document.addEventListener("click", closePops)

async function loadCurrent() {
  const id = $("sequence").value
  const method = $("method").value
  const item = state.catalog.find((entry) => entry.id === id)
  $("metric").textContent = `Loading ${id}…`
  if (item && item.cached && (method === "auto" || method === item.cached_method)) {
    await loadSequence(id)
    return
  }
  await startJob({ sequence: id, mode: "cached", method })
}

function showProgress(title) {
  $("progress").classList.remove("hidden")
  $("progress-title").textContent = title
  $("bar").style.width = "0%"
  $("progress-log").textContent = ""
  document.querySelectorAll("#phases li").forEach((item) => item.classList.remove("active", "done"))
}

function hideProgress() {
  $("progress").classList.add("hidden")
}

const phaseOrder = ["validate", "vo", "ba", "reconstruct", "encode", "done"]
function messageFrom(payload, fallback) {
  const detail = payload?.detail ?? payload?.error ?? payload?.message
  if (Array.isArray(detail)) {
    return detail.map((item) => item?.msg || item?.message || String(item)).join("; ")
  }
  if (detail && typeof detail === "object") return JSON.stringify(detail)
  if (typeof detail === "string" && detail.trim()) return detail.split("\n")[0]
  if (typeof fallback === "string" && fallback.trim()) return fallback.trim().slice(0, 400)
  return "The request failed."
}

async function readBody(response) {
  const text = await response.text()
  if (!text) return { json: null, text: "" }
  try {
    return { json: JSON.parse(text), text }
  } catch {
    return { json: null, text }
  }
}

function paintJob(job) {
  const percent = Number(job?.percent)
  $("bar").style.width = `${Number.isFinite(percent) ? percent : 0}%`
  const logs = Array.isArray(job?.logs) ? job.logs.slice(-8).join("\n") : ""
  $("progress-log").textContent = job?.error ? String(job.error).split("\n").slice(-8).join("\n") : logs
  const index = phaseOrder.indexOf(job?.phase)
  document.querySelectorAll("#phases li").forEach((item) => {
    const itemIndex = phaseOrder.indexOf(item.dataset.phase)
    item.classList.toggle("done", index > itemIndex)
    item.classList.toggle("active", job?.phase === item.dataset.phase)
  })
}

async function watchJob(job) {
  const id = job?.id
  if (!id) throw new Error(messageFrom(job, "The server did not return a job id."))
  showProgress(job?.sequence || id)
  paintJob(job)
  let latest = job
  for (let attempt = 0; attempt < 4000; attempt += 1) {
    const response = await fetch(`/api/jobs/${id}`)
    const body = await readBody(response)
    if (!response.ok) throw new Error(messageFrom(body.json, body.text || `Job status failed (${response.status}).`))
    latest = body.json || latest
    paintJob(latest)
    if (latest?.done) return latest
    await new Promise((resolve) => setTimeout(resolve, 400))
  }
  throw new Error("The reconstruction timed out.")
}

async function startJob(body) {
  const response = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  })
  const parsed = await readBody(response)
  if (!response.ok) throw new Error(messageFrom(parsed.json, parsed.text || `Could not start the job (${response.status}).`))
  const finished = await watchJob(parsed.json)
  hideProgress()
  if (finished?.error) throw new Error(String(finished.error).split("\n")[0])
  const sequence = finished?.sequence
  if (!sequence) throw new Error("The job finished without a sequence id.")
  await refreshCatalog(sequence)
  await loadSequence(sequence)
}

$("rerun").addEventListener("click", async () => {
  const id = $("sequence").value
  if (!id) return
  closePops()
  try {
    await startJob({ sequence: id, mode: "rerun", method: $("method").value || "auto" })
  } catch (error) {
    hideProgress()
    $("metric").textContent = error?.message || "The request failed."
  }
})

const dialog = $("upload-dialog")
$("upload-open").addEventListener("click", () => dialog.showModal())
$("upload-cancel").addEventListener("click", () => dialog.close())
const drop = $("drop")
drop.addEventListener("click", () => $("zip-file").click())
drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("hot") })
drop.addEventListener("dragleave", () => drop.classList.remove("hot"))
drop.addEventListener("drop", (event) => {
  event.preventDefault()
  drop.classList.remove("hot")
  const file = event.dataTransfer.files[0]
  if (file) {
    const transfer = new DataTransfer()
    transfer.items.add(file)
    $("zip-file").files = transfer.files
    drop.textContent = file.name
  }
})
$("zip-file").addEventListener("change", () => {
  const file = $("zip-file").files[0]
  if (file) drop.textContent = file.name
})

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault()
  const file = $("zip-file").files[0]
  const path = $("local-path").value.trim()
  const name = $("local-name").value.trim()
  dialog.close()
  try {
    if (file) {
      const form = new FormData()
      form.append("file", file)
      if (name) form.append("name", name)
      form.append("mode", "rerun")
      const response = await fetch("/api/upload", { method: "POST", body: form })
      const parsed = await readBody(response)
      if (!response.ok) throw new Error(messageFrom(parsed.json, parsed.text || `Upload failed (${response.status}).`))
      const finished = await watchJob(parsed.json)
      hideProgress()
      if (finished?.error) throw new Error(String(finished.error).split("\n")[0])
      const sequence = finished?.sequence
      if (!sequence) throw new Error("The upload finished without a sequence id.")
      await refreshCatalog(sequence)
      await loadSequence(sequence)
      return
    }
    if (!path) throw new Error("Drop a zip or paste a folder path")
    await startJob({ path, name: name || undefined, mode: "rerun", method: "auto" })
  } catch (error) {
    hideProgress()
    $("metric").textContent = error?.message || "The request failed."
  }
})

video.addEventListener("loadedmetadata", () => {
  if (state.scene) seek(state.frame, !state.playing)
})
video.addEventListener("ended", () => {
  if (!state.loop) {
    state.playing = false
    $("play").classList.remove("playing")
    $("play").setAttribute("aria-label", "Play")
  }
})

refreshCatalog().then(() => {
  const preferred = state.catalog.find((item) => item.id === "seq10" && item.cached)
    || state.catalog.find((item) => item.cached)
  if (preferred) {
    $("sequence").value = preferred.id
    fillMethods()
    loadSequence(preferred.id).catch((error) => { $("metric").textContent = error?.message || "The request failed." })
  }
}).catch((error) => { $("metric").textContent = error?.message || "The request failed." })
