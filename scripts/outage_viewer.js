"use strict";

// Matches write_ply() in outage_candidates.py. No external libraries or services.
function parsePLY(buffer) {
  const prefix = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 4096)));
  const end = prefix.indexOf("end_header\n");
  if (end < 0) throw new Error("Point cloud has no supported PLY header.");
  const header = prefix.slice(0, end);
  const properties = [...header.matchAll(/^property (.+)$/gm)].map(match => match[1]);
  const count = Number(header.match(/^element vertex (\d+)$/m)?.[1]);
  if (!header.startsWith("ply\nformat binary_little_endian 1.0\n") ||
      properties.join(",") !== "float x,float y,float z,uchar red,uchar green,uchar blue" ||
      !Number.isSafeInteger(count) || count < 1) {
    throw new Error("Unsupported or empty PLY. Re-export this scene with the outage script.");
  }
  const offset = end + "end_header\n".length;
  if (buffer.byteLength !== offset + count * 15) throw new Error("Point cloud download is incomplete or has an unexpected layout.");
  const data = new DataView(buffer, offset);
  const positions = new Float32Array(count * 3), colors = new Uint8Array(count * 3);
  for (let i = 0; i < count; i++) {
    for (let axis = 0; axis < 3; axis++) {
      const value = data.getFloat32(i * 15 + axis * 4, true);
      if (!Number.isFinite(value)) throw new Error("Point cloud contains a non-finite position.");
      // Camera coordinates to Y-up display; colors are the saved predictions.
      positions[i * 3 + axis] = axis === 0 ? value : -value;
      colors[i * 3 + axis] = data.getUint8(i * 15 + 12 + axis);
    }
  }
  return {positions, colors, count};
}

// Same lightweight WebGL approach as static/js/experiments.js, with one shared
// canvas for every scene so browsing a large sweep does not exhaust GPU contexts.
class OutageCloudView {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext("webgl", {antialias: true});
    if (!gl) throw new Error("WebGL is unavailable. Enable browser hardware acceleration, or use Video, Images or the PLY download.");
    const shader = (type, source) => {
      const value = gl.createShader(type);
      gl.shaderSource(value, source); gl.compileShader(value);
      if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(value));
      return value;
    };
    this.program = gl.createProgram();
    const vertex = shader(gl.VERTEX_SHADER, `
      attribute vec3 position; attribute vec3 color; varying vec3 vColor;
      uniform vec2 angles; uniform vec2 pan;
      uniform float zoom; uniform float aspect; uniform float pointSize; uniform float depthRange;
      void main() {
        vec3 p = position;
        float c = cos(angles.x), s = sin(angles.x);
        p = vec3(c*p.x+s*p.z, p.y, -s*p.x+c*p.z);
        c = cos(angles.y); s = sin(angles.y);
        p = vec3(p.x, c*p.y-s*p.z, s*p.y+c*p.z);
        gl_Position = vec4((p.x*zoom+pan.x)/aspect, p.y*zoom+pan.y, -p.z/depthRange, 1.);
        gl_PointSize = pointSize; vColor = color;
      }`);
    const fragment = shader(gl.FRAGMENT_SHADER, `
      precision mediump float; varying vec3 vColor;
      void main() {
        if (distance(gl_PointCoord, vec2(.5)) > .5) discard;
        gl_FragColor = vec4(vColor, 1.);
      }`);
    gl.attachShader(this.program, vertex); gl.attachShader(this.program, fragment); gl.linkProgram(this.program);
    gl.deleteShader(vertex); gl.deleteShader(fragment);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
    this.buffers = [gl.createBuffer(), gl.createBuffer()];
    this.uniforms = Object.fromEntries(["angles", "pan", "zoom", "aspect", "pointSize", "depthRange"].map(name => [name, gl.getUniformLocation(this.program, name)]));
    this.attributes = ["position", "color"].map(name => gl.getAttribLocation(this.program, name));
    this.count = 0; this.pointSize = 3;
    this.reset();
    const pointers = new Map();
    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("pointerdown", event => {
      canvas.focus(); canvas.setPointerCapture(event.pointerId);
      pointers.set(event.pointerId, [event.clientX, event.clientY]);
    });
    canvas.addEventListener("pointermove", event => {
      if (!pointers.has(event.pointerId)) return;
      const old = [...pointers.values()];
      const last = pointers.get(event.pointerId);
      pointers.set(event.pointerId, [event.clientX, event.clientY]);
      const current = [...pointers.values()];
      if (current.length === 2) {
        const distance = points => Math.hypot(points[0][0]-points[1][0], points[0][1]-points[1][1]);
        this.zoomBy(distance(current) / Math.max(distance(old), 1));
        this.panBy((current[0][0]+current[1][0]-old[0][0]-old[1][0])/2, (current[0][1]+current[1][1]-old[0][1]-old[1][1])/2);
      } else if (event.shiftKey || event.buttons === 2) {
        this.panBy(event.clientX-last[0], event.clientY-last[1]);
      } else {
        this.angles[0] += (event.clientX-last[0])*.008;
        this.angles[1] += (event.clientY-last[1])*.008;
      }
      this.draw();
    });
    ["pointerup", "pointercancel", "lostpointercapture"].forEach(name => canvas.addEventListener(name, event => pointers.delete(event.pointerId)));
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1);
      this.zoomBy(Math.exp(-pixels*.0015)); this.draw();
    }, {passive: false});
    canvas.addEventListener("dblclick", () => {this.reset(); this.draw();});
    canvas.addEventListener("keydown", event => {
      const changes = {ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, -.12], ArrowDown: [0, .12]};
      if (changes[event.key]) this.angles = this.angles.map((value, i) => value+changes[event.key][i]);
      else if (event.key === "Home") this.reset();
      else if (event.key === "+" || event.key === "=") this.zoomBy(1.2);
      else if (event.key === "-") this.zoomBy(1/1.2);
      else return;
      event.preventDefault(); this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }
  reset() {
    this.angles = [.3, -.15]; this.pan = [0, 0];
    const aspect = this.canvas.clientWidth && this.canvas.clientHeight ? this.canvas.clientWidth/this.canvas.clientHeight : (this.aspect || 1);
    this.zoom = .85*Math.min(1, aspect);
  }
  zoomBy(factor) { this.zoom = Math.max(.02, Math.min(100, this.zoom*factor)); }
  panBy(dx, dy) {
    this.pan[0] += 2*dx/Math.max(1, this.canvas.clientHeight);
    this.pan[1] -= 2*dy/Math.max(1, this.canvas.clientHeight);
  }
  set(cloud) {
    // Fit central bounds so isolated outliers cannot shrink the scene. Every
    // saved point is still uploaded and can be inspected by panning/zooming.
    const axes = [[], [], []];
    const step = Math.max(1, Math.ceil(cloud.count/20000));
    for (let i = 0; i < cloud.count; i += step) {
      for (let axis = 0; axis < 3; axis++) axes[axis].push(cloud.positions[i*3+axis]);
    }
    axes.forEach(values => values.sort((a, b) => a-b));
    const low = axes.map(values => values[Math.floor((values.length-1)*.02)]);
    const high = axes.map(values => values[Math.ceil((values.length-1)*.98)]);
    const center = low.map((value, i) => (value+high[i])/2);
    const radius = Math.max(...high.map((value, i) => (value-low[i])/2), .000001);
    let extent = 1;
    for (let i = 0; i < cloud.positions.length; i++) {
      cloud.positions[i] = (cloud.positions[i]-center[i%3])/radius;
      extent = Math.max(extent, Math.abs(cloud.positions[i]));
    }
    this.depthRange = extent*2; this.count = cloud.count;
    const gl = this.gl;
    [cloud.positions, cloud.colors].forEach((data, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[i]); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    });
    this.reset(); this.draw();
  }
  clear() {
    this.count = 0;
    for (const buffer of this.buffers) {
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER, buffer);
      this.gl.bufferData(this.gl.ARRAY_BUFFER, 0, this.gl.STATIC_DRAW);
    }
    this.draw();
  }
  draw() {
    const gl = this.gl, canvas = this.canvas;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(canvas.clientWidth*ratio), height = Math.round(canvas.clientHeight*ratio);
    if (!width || !height) return;
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    this.aspect = width/height;
    gl.viewport(0, 0, width, height); gl.clearColor(.055, .075, .10, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.count) return;
    gl.enable(gl.DEPTH_TEST); gl.useProgram(this.program);
    this.buffers.forEach((buffer, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(this.attributes[i]);
      gl.vertexAttribPointer(this.attributes[i], 3, i ? gl.UNSIGNED_BYTE : gl.FLOAT, Boolean(i), 0, 0);
    });
    gl.uniform2fv(this.uniforms.angles, this.angles); gl.uniform2fv(this.uniforms.pan, this.pan);
    gl.uniform1f(this.uniforms.zoom, this.zoom); gl.uniform1f(this.uniforms.aspect, width/height);
    gl.uniform1f(this.uniforms.pointSize, this.pointSize*ratio); gl.uniform1f(this.uniforms.depthRange, this.depthRange);
    gl.drawArrays(gl.POINTS, 0, this.count);
  }
}

function setupGallery() {
  const $ = selector => document.querySelector(selector);
  const scene = $("#scene"), dataset = $("#dataset"), status = $("#status");
  const scenes = [...scene.options];
  let view, mode = "cloud", request, loadedPath, loadingPath, current;
  for (const name of new Set(scenes.map(option => option.dataset.dataset))) dataset.add(new Option(name, name));

  async function loadCloud() {
    if (!current || current.dataset.cloud !== "true" || loadedPath === current.value || loadingPath === current.value) return;
    const option = current, controller = new AbortController();
    request?.abort(); request = controller; loadingPath = option.value;
    status.textContent = "Loading full point cloud…";
    try {
      if (location.protocol === "file:") throw new Error("Interactive 3D needs HTTP. Open this gallery through your localhost preview server.");
      view ??= new OutageCloudView($("canvas"));
      view.pointSize = Number($("#point-size").value);
      const response = await fetch(option.value+"/final.ply", {signal: controller.signal});
      if (!response.ok) throw new Error(`Could not load point cloud (HTTP ${response.status}).`);
      const cloud = parsePLY(await response.arrayBuffer());
      if (controller.signal.aborted) return;
      view.set(cloud); loadedPath = option.value;
      if (mode === "cloud") status.textContent = `${cloud.count.toLocaleString()} points · Full saved cloud · Fit uses central bounds; zoom and pan to inspect outliers`;
      option.dataset.points = String(cloud.count);
    } catch (error) {
      if (!controller.signal.aborted) status.textContent = error.message;
    } finally {
      if (request === controller) loadingPath = null;
    }
  }
  function showMode(tab) {
    mode = tab;
    document.querySelectorAll("[data-tab]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.tab === tab)));
    for (const name of ["cloud", "video", "images"]) $("#"+name).hidden = name !== tab;
    if (tab !== "video") $("video").pause();
    if (!current) return;
    if (current.dataset[tab === "images" ? "preview" : tab] !== "true") {
      status.textContent = "This scene has no saved "+(tab === "cloud" ? "point cloud" : tab === "video" ? "video" : "preview")+". Check Run details or the errors below.";
    } else if (tab === "cloud") {
      status.textContent = loadedPath === current.value ? `${Number(current.dataset.points).toLocaleString()} points · Full saved cloud` : "Loading full point cloud…";
      loadCloud(); view?.draw();
    } else status.textContent = tab === "video" ? "Causal map growth followed by an orbit of the same final map. Use the video fullscreen control to enlarge." : "Final reconstruction and representative inputs. Open an image to inspect it separately.";
  }
  function selectScene() {
    request?.abort(); loadingPath = null; loadedPath = null; view?.clear();
    current = scene.selectedOptions[0];
    const video = $("video"); video.pause(); video.removeAttribute("src"); video.removeAttribute("poster"); video.load();
    $("#images").replaceChildren();
    $("#previous").disabled = scene.selectedIndex <= 0;
    $("#next").disabled = scene.selectedIndex < 0 || scene.selectedIndex >= scene.options.length-1;
    $("#scene-count").textContent = scene.options.length ? `${scene.selectedIndex+1} / ${scene.options.length} scenes` : "0 scenes";
    if (!current) { status.textContent = "No saved scenes found."; return; }
    $("#title").textContent = current.textContent;
    const base = current.value;
    if (location.hash.slice(1) !== base) location.hash = base;
    for (const [id, file, available] of [["ply", "final.ply", "cloud"], ["details", "run.json", null], ["sheet", "preview.jpg", "preview"]]) {
      $("#"+id).href = base+"/"+file; $("#"+id).hidden = available && current.dataset[available] !== "true";
    }
    if (current.dataset.video === "true") video.src = base+"/preview.mp4";
    if (current.dataset.preview === "true") {
      video.poster = base+"/preview.jpg";
      const files = ["preview.jpg", ...(current.dataset.views === "true" ? ["view-0.jpg", "view-1.jpg", "view-2.jpg"] : [])];
      files.forEach((file, i) => {
        const link = document.createElement("a"), image = document.createElement("img");
        link.href = base+"/"+file; link.target = "_blank"; link.rel = "noopener";
        image.src = link.href; image.loading = "lazy";
        image.alt = i ? `Final point cloud, viewpoint ${i}` : "Three final reconstruction viewpoints and representative actual inputs";
        link.append(image); $("#images").append(link);
      });
    }
    showMode(mode);
  }
  function filterScenes(path) {
    scene.replaceChildren(...scenes.filter(option => !dataset.value || option.dataset.dataset === dataset.value));
    if ([...scene.options].some(option => option.value === path)) scene.value = path;
    else scene.selectedIndex = scene.options.length ? 0 : -1;
    selectScene();
  }
  dataset.addEventListener("change", () => filterScenes(scene.value));
  scene.addEventListener("change", selectScene);
  for (const [id, offset] of [["previous", -1], ["next", 1]]) $("#"+id).addEventListener("click", () => { scene.selectedIndex += offset; selectScene(); });
  document.querySelectorAll("[data-tab]").forEach(button => button.addEventListener("click", () => showMode(button.dataset.tab)));
  $("#reset").addEventListener("click", () => { view?.reset(); view?.draw(); });
  for (const [id, factor] of [["zoom-in", 1.3], ["zoom-out", 1/1.3]]) $("#"+id).addEventListener("click", () => { view?.zoomBy(factor); view?.draw(); });
  $("#point-size").addEventListener("input", event => { if (view) { view.pointSize = Number(event.target.value); view.draw(); } });
  $("#fullscreen").addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else if ($("#viewport").requestFullscreen) await $("#viewport").requestFullscreen();
      else status.textContent = "Fullscreen is unavailable in this browser. You can still zoom and pan in the large viewer.";
    } catch (error) { status.textContent = "Could not enter fullscreen: "+error.message; }
  });
  document.addEventListener("fullscreenchange", () => { $("#fullscreen").textContent = document.fullscreenElement ? "Exit fullscreen" : "Fullscreen"; view?.draw(); });
  window.addEventListener("hashchange", () => {
    const path = location.hash.slice(1);
    if (path === current?.value || !scenes.some(option => option.value === path)) return;
    dataset.value = ""; filterScenes(path);
  });
  filterScenes(location.hash.slice(1));
}

if (typeof document !== "undefined") setupGallery();
