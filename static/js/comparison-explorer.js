"use strict";

// Binary XYZRGB previews follow the same PLY layout as scripts/outage_viewer.js.
// Coordinates already include the videos' display alignment; do not refit them.
function parseComparisonPLY(buffer) {
  const prefix = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 4096)));
  const end = prefix.indexOf("end_header\n");
  const header = prefix.slice(0, end);
  const properties = [...header.matchAll(/^property (.+)$/gm)].map(match => match[1]);
  const count = Number(header.match(/^element vertex (\d+)$/m)?.[1]);
  if (end < 0 || !header.startsWith("ply\nformat binary_little_endian 1.0\n") ||
      properties.join(",") !== "float x,float y,float z,uchar red,uchar green,uchar blue" ||
      !Number.isSafeInteger(count) || count < 1 || buffer.byteLength !== end+11+count*15) {
    throw new Error("Invalid point-cloud preview.");
  }
  const data = new DataView(buffer, end+11);
  const positions = new Float32Array(count*3), colors = new Uint8Array(count*3);
  for (let i=0; i<count; i++) {
    for (let axis=0; axis<3; axis++) {
      const value = data.getFloat32(i*15+axis*4, true);
      if (!Number.isFinite(value)) throw new Error("Invalid point position.");
      positions[i*3+axis] = value;
      colors[i*3+axis] = data.getUint8(i*15+12+axis);
    }
  }
  return {positions, colors, count};
}

const cloudDot = (a,b) => a.reduce((sum,value,i) => sum+value*b[i], 0);
const cloudCross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const cloudUnit = a => a.map(value => value/Math.hypot(...a));
function cloudRotate(vector, axis, angle) {
  const c=Math.cos(angle), s=Math.sin(angle), cross=cloudCross(axis,vector), dot=cloudDot(axis,vector);
  return vector.map((value,i) => value*c+cross[i]*s+axis[i]*dot*(1-c));
}
function comparisonCameraMatrix(data, state, aspect) {
  const camera = data.cameras[state.frame % data.cameras.length];
  const up = cloudUnit(data.up);
  let offset = camera.eye.map((value,i) => value-data.target[i]);
  let right = camera.basis.map(row => row[0]);
  offset = cloudRotate(offset,up,state.angles[0]);
  right = cloudRotate(right,up,state.angles[0]);
  offset = cloudRotate(offset,right,state.angles[1]);
  const eye = data.target.map((value,i) => value+offset[i]/state.zoom);
  const forward = cloudUnit(offset.map(value => -value));
  const cameraUp = cloudUnit(cloudCross(right,forward));
  const fx = 1/Math.tan(data.horizontal_fov_degrees*Math.PI/360), fy=fx*aspect;
  const x = right.map((value,i) => value*fx+forward[i]*state.pan[0]);
  const y = cameraUp.map((value,i) => value*fy+forward[i]*state.pan[1]);
  const rows = [[...x,-cloudDot(x,eye)], [...y,-cloudDot(y,eye)],
                [...forward,-cloudDot(forward,eye)-.2], [...forward,-cloudDot(forward,eye)]];
  return new Float32Array([0,1,2,3].flatMap(col => rows.map(row => row[col])));
}

// Uses the existing dependency-free viewer's pointer, touch and keyboard pattern.
class ComparisonPointView {
  constructor(canvas, onChange) {
    this.canvas=canvas; this.onChange=onChange; this.count=0;
    this.state={angles:[0,0],pan:[0,0],zoom:1,frame:0};
    const gl=this.gl=canvas.getContext("webgl",{antialias:true,preserveDrawingBuffer:true});
    if (!gl) throw new Error("3D is unavailable.");
    const shader=(type,source) => {
      const value=gl.createShader(type);gl.shaderSource(value,source);gl.compileShader(value);
      if (!gl.getShaderParameter(value,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(value));
      return value;
    };
    const vertex=shader(gl.VERTEX_SHADER,`
      attribute vec3 position; attribute vec3 color; varying vec3 vColor;
      uniform mat4 camera; uniform float pointSize;
      void main(){gl_Position=camera*vec4(position,1.);gl_PointSize=pointSize;vColor=color;}`);
    const fragment=shader(gl.FRAGMENT_SHADER,`
      precision mediump float; varying vec3 vColor;
      void main(){if(distance(gl_PointCoord,vec2(.5))>.5)discard;gl_FragColor=vec4(vColor,1.);}`);
    this.program=gl.createProgram();gl.attachShader(this.program,vertex);gl.attachShader(this.program,fragment);gl.linkProgram(this.program);
    gl.deleteShader(vertex);gl.deleteShader(fragment);
    if (!gl.getProgramParameter(this.program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
    this.buffers=[gl.createBuffer(),gl.createBuffer()];
    this.attributes=["position","color"].map(name=>gl.getAttribLocation(this.program,name));
    this.matrix=gl.getUniformLocation(this.program,"camera");this.pointSize=gl.getUniformLocation(this.program,"pointSize");
    const pointers=new Map();
    const pan=(dx,dy) => {
      this.state.pan[0]+=2*dx/Math.max(1,canvas.clientWidth);
      this.state.pan[1]-=2*dy/Math.max(1,canvas.clientHeight);
    };
    const zoom=factor => {this.state.zoom=Math.max(.08,Math.min(30,this.state.zoom*factor));};
    canvas.addEventListener("contextmenu",event=>event.preventDefault());
    canvas.addEventListener("pointerdown",event=>{
      canvas.focus({preventScroll:true});canvas.setPointerCapture(event.pointerId);
      pointers.set(event.pointerId,[event.clientX,event.clientY]);
    });
    canvas.addEventListener("pointermove",event=>{
      if (!pointers.has(event.pointerId)) return;
      const old=[...pointers.values()],last=pointers.get(event.pointerId);
      pointers.set(event.pointerId,[event.clientX,event.clientY]);const current=[...pointers.values()];
      if (current.length===2) {
        const distance=p=>Math.hypot(p[0][0]-p[1][0],p[0][1]-p[1][1]);
        zoom(distance(current)/Math.max(distance(old),1));
        pan((current[0][0]+current[1][0]-old[0][0]-old[1][0])/2,(current[0][1]+current[1][1]-old[0][1]-old[1][1])/2);
      } else if (event.shiftKey || event.buttons===2) pan(event.clientX-last[0],event.clientY-last[1]);
      else {
        this.state.angles[0]-=(event.clientX-last[0])*.008;
        this.state.angles[1]=Math.max(-1.4,Math.min(1.4,this.state.angles[1]+(event.clientY-last[1])*.008));
      }
      this.onChange();
    });
    ["pointerup","pointercancel","lostpointercapture"].forEach(name=>canvas.addEventListener(name,event=>pointers.delete(event.pointerId)));
    canvas.addEventListener("wheel",event=>{
      event.preventDefault();const pixels=event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?canvas.clientHeight:1);
      zoom(Math.exp(-pixels*.0015));this.onChange();
    },{passive:false});
    canvas.addEventListener("keydown",event=>{
      const changes={ArrowLeft:[.12,0],ArrowRight:[-.12,0],ArrowUp:[0,-.12],ArrowDown:[0,.12]};
      if (changes[event.key]) {
        this.state.angles[0]+=changes[event.key][0];
        this.state.angles[1]=Math.max(-1.4,Math.min(1.4,this.state.angles[1]+changes[event.key][1]));
      } else if (event.key==="Home") {this.state.angles=[0,0];this.state.pan=[0,0];this.state.zoom=1;this.state.frame=0;}
      else if (event.key==="+" || event.key==="=") zoom(1.2);
      else if (event.key==="-") zoom(1/1.2);
      else return;
      event.preventDefault();this.onChange();
    });
    new ResizeObserver(()=>this.draw()).observe(canvas);
  }
  set(cloud,data,state) {
    this.data=data;this.state=state;this.count=cloud.count;
    [cloud.positions,cloud.colors].forEach((value,i)=>{
      this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.buffers[i]);this.gl.bufferData(this.gl.ARRAY_BUFFER,value,this.gl.STATIC_DRAW);
    });
    this.draw();
  }
  clear(){this.count=0;this.draw();}
  draw() {
    const gl=this.gl,canvas=this.canvas,ratio=Math.min(devicePixelRatio,2);
    const w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
    if (!w || !h) return;
    if (canvas.width!==w || canvas.height!==h) {canvas.width=w;canvas.height=h;}
    gl.viewport(0,0,w,h);gl.clearColor(232/255,236/255,241/255,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    if (!this.count) return;
    gl.enable(gl.DEPTH_TEST);gl.useProgram(this.program);
    this.buffers.forEach((buffer,i)=>{
      gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.enableVertexAttribArray(this.attributes[i]);
      gl.vertexAttribPointer(this.attributes[i],3,i===0?gl.FLOAT:gl.UNSIGNED_BYTE,i===1,0,0);
    });
    gl.uniformMatrix4fv(this.matrix,false,comparisonCameraMatrix(this.data,this.state,w/h));
    gl.uniform1f(this.pointSize,Math.max(2.2,canvas.clientWidth/180)*ratio);
    gl.drawArrays(gl.POINTS,0,this.count);
  }
}

let comparisonCatalogPromise;
function readComparisonCatalog() {
  if (!comparisonCatalogPromise) {
    const url=document.querySelector("script[data-cloud-manifest]").dataset.cloudManifest;
    comparisonCatalogPromise=fetch(url).then(response=>{
      if (!response.ok) throw new Error("Cloud catalog could not load.");
      return response.json();
    }).catch(error=>{comparisonCatalogPromise=null;throw error;});
  }
  return comparisonCatalogPromise;
}

class ComparisonExplorer {
  constructor(section,grid) {
    this.section=section;this.grid=grid;this.videos=[...grid.querySelectorAll("video")];this.views=[];
    this.mode="video";this.generation=0;this.root=this.videos[0].getAttribute("src").split("?")[0].replace(/[^/]+$/,"");
    this.buttons=[...section.querySelectorAll("[data-comparison-mode]")];
    this.playback=section.querySelector(".playback-controls");this.reset=section.querySelector("[data-reset-cloud]");
    this.status=section.querySelector("[data-cloud-status]");this.help=section.querySelector("[data-cloud-help]");
    this.canvases=[...grid.querySelectorAll("figure")].map((figure,i)=>{
      const canvas=document.createElement("canvas");canvas.className="comparison-cloud";canvas.tabIndex=0;canvas.hidden=true;
      canvas.setAttribute("aria-label",figure.querySelector("figcaption").textContent.trim()+" interactive reconstruction");
      canvas.setAttribute("aria-describedby",this.help.id);figure.appendChild(canvas);return canvas;
    });
    this.buttons.forEach(button=>{
      button.disabled=false;button.addEventListener("click",()=>this.setMode(button.dataset.comparisonMode));
    });
    this.reset.addEventListener("click",()=>{
      if (!this.state) return;
      this.state.angles=[0,0];this.state.pan=[0,0];this.state.zoom=1;this.state.frame=0;this.draw();
    });
  }
  draw(){this.views.forEach(view=>view.draw());}
  select(root) {
    if (root===this.root) return;
    this.root=root;this.loadedRoot=null;this.generation++;this.abort?.abort();this.status.hidden=true;
    if (this.mode==="cloud") this.load();
  }
  setMode(mode) {
    if (mode===this.mode) return;
    this.mode=mode;const cloud=mode==="cloud";
    this.videos.forEach(video=>{video.pause();video.hidden=cloud;});
    this.canvases.forEach(canvas=>{canvas.hidden=!cloud;});
    this.playback.hidden=cloud;this.reset.hidden=!cloud;this.help.hidden=!cloud;this.status.hidden=true;
    this.buttons.forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.comparisonMode===mode)));
    if (cloud) {
      if (this.loadedRoot===this.root) this.draw();else this.load();
    } else {
      this.generation++;this.abort?.abort();this.grid.setAttribute("aria-busy","false");
    }
  }
  async load() {
    const generation=++this.generation,root=this.root;
    this.abort?.abort();this.abort=new AbortController();const signal=this.abort.signal;
    this.grid.setAttribute("aria-busy","true");this.reset.disabled=true;this.status.hidden=false;this.status.textContent="Loading point clouds…";
    this.views.forEach(view=>view.clear());
    try {
      if (location.protocol==="file:") throw new Error("Open this page through a local web server to explore in 3D.");
      while (this.views.length<this.canvases.length) {
        this.views.push(new ComparisonPointView(this.canvases[this.views.length],()=>this.draw()));
      }
      const catalog=await readComparisonCatalog();
      if (generation!==this.generation || this.mode!=="cloud") return;
      const data=catalog.cases[root];
      if (!data || data.methods.length!==this.views.length) throw new Error("Cloud selection is unavailable.");
      const clouds=await Promise.all(data.methods.map(async method=>{
        const response=await fetch(method.file,{signal});if (!response.ok) throw new Error("Cloud download failed.");
        const cloud=parseComparisonPLY(await response.arrayBuffer());
        if (cloud.count!==method.points) throw new Error("Incomplete point cloud.");
        return cloud;
      }));
      if (generation!==this.generation || this.mode!=="cloud") return;
      if (this.scene!==data.scene) {
        this.state={angles:[0,0],pan:[0,0],zoom:1,frame:Math.round(this.videos[0].currentTime*data.fps)%data.cameras.length};
      }
      this.scene=data.scene;
      clouds.forEach((cloud,i)=>{
        this.views[i].set(cloud,data,this.state);
        this.canvases[i].setAttribute("aria-label",`${data.methods[i].name} point cloud, ${data.scene}, ${data.condition}`);
      });
      this.loadedRoot=root;this.grid.setAttribute("aria-busy","false");this.status.hidden=true;this.reset.disabled=false;
    } catch (error) {
      if (generation!==this.generation || error.name==="AbortError") return;
      this.loadedRoot=null;this.setMode("video");this.status.hidden=false;
      this.status.textContent=location.protocol==="file:"?error.message:"The 3D view could not load. Videos are available; you can try Explore 3D again.";
    }
  }
}
