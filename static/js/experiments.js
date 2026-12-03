"use strict";

// A small point-cloud renderer; no external libraries or network dependencies.
class CloudView {
  constructor(canvas, onChange = () => {}) {
    this.canvas = canvas; this.pointSize = 2;
    this.gl = canvas.getContext("webgl", {antialias: true, preserveDrawingBuffer: true});
    if (!this.gl) throw new Error("3D inspection requires WebGL. The video comparisons remain available above.");
    const gl = this.gl;
    const shader = (type, source) => {
      const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, `
      attribute vec3 position; attribute vec3 color; varying vec3 vColor;
      uniform vec3 center; uniform vec2 angles; uniform vec2 pan;
      uniform float radius; uniform float zoom; uniform float aspect; uniform float pointSize;
      void main(){
        vec3 p=(position-center)/radius;
        float c=cos(angles.x),s=sin(angles.x);
        p=vec3(c*p.x+s*p.z,p.y,-s*p.x+c*p.z);
        c=cos(angles.y);s=sin(angles.y);
        p=vec3(p.x,c*p.y-s*p.z,s*p.y+c*p.z);
        gl_Position=vec4((p.x*zoom+pan.x)/aspect,p.y*zoom+pan.y,-p.z*.15,1.);
        gl_PointSize=pointSize;vColor=color;
      }`));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `precision mediump float;varying vec3 vColor;uniform bool roundPoints;void main(){if(roundPoints && distance(gl_PointCoord,vec2(.5))>.5)discard;gl_FragColor=vec4(vColor,1.);}`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    this.program=program;this.position=gl.createBuffer();this.color=gl.createBuffer();
    this.reset(); this.count=0; this.onChange=onChange;
    let last=null;
    canvas.addEventListener("pointerdown", e=>{last=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener("pointermove", e=>{
      if (!last) return;
      const dx=e.clientX-last[0],dy=e.clientY-last[1];last=[e.clientX,e.clientY];
      if(e.shiftKey){this.pan[0]+=dx/200;this.pan[1]-=dy/200;}
      else{this.angles[0]+=dx*.008;this.angles[1]+=dy*.008;}
      this.draw();this.onChange();
    });
    ["pointerup","pointercancel","lostpointercapture"].forEach(event=>canvas.addEventListener(event,()=>{last=null;}));
    canvas.addEventListener("wheel",e=>{e.preventDefault();this.zoom=Math.max(.2,Math.min(8,this.zoom*Math.exp(-e.deltaY*.001)));this.draw();},{passive:false});
    canvas.addEventListener("keydown",e=>{
      const changes={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,-.12],ArrowDown:[0,.12]};
      if(changes[e.key]){e.preventDefault();this.angles=this.angles.map((v,i)=>v+changes[e.key][i]);this.draw();}
      if(e.key==='Home'){e.preventDefault();this.reset();this.draw();}
    });
    new ResizeObserver(()=>this.draw()).observe(canvas);
  }
  reset(){this.angles=[.35,-.2];this.pan=[0,0];this.zoom=.9;}
  bounds(positions){
    const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
    for(let i=0;i<positions.length;i++) {let d=i%3;lo[d]=Math.min(lo[d],positions[i]);hi[d]=Math.max(hi[d],positions[i]);}
    this.center=lo.map((v,i)=>(v+hi[i])/2);this.radius=Math.max(...hi.map((v,i)=>(v-lo[i])/2))*1.12 || 1;
  }
  set(cloud, keepBounds=false){
    const gl=this.gl,trajectory=cloud.trajectory || [],cameraLines=cloud.camera_lines || [],cameraPoints=cloud.camera_points || [];
    this.count=cloud.positions.length/3;this.lineCount=trajectory.length/3;
    this.cameraLineCount=cameraLines.length/3;this.cameraPointCount=cameraPoints.length/3;
    if(!keepBounds)this.bounds(cloud.positions);
    const positions=cloud.positions.concat(trajectory,cameraLines,cameraPoints), colors=cloud.colors.slice();
    for(let i=0;i<this.lineCount;i++)colors.push(255,166,100);
    for(let i=0;i<this.cameraLineCount+this.cameraPointCount;i++)colors.push(71,205,255);
    gl.bindBuffer(gl.ARRAY_BUFFER,this.position);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(positions),gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER,this.color);gl.bufferData(gl.ARRAY_BUFFER,new Uint8Array(colors),gl.STATIC_DRAW);this.draw();
  }
  draw(){
    const gl=this.gl,canvas=this.canvas;
    const ratio=Math.min(devicePixelRatio,2),w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
    if(!w||!h)return;
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    gl.viewport(0,0,w,h);gl.clearColor(.055,.075,.10,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    if(!this.count)return;
    gl.enable(gl.DEPTH_TEST);gl.useProgram(this.program);
    for(const [name,buffer,type,normalized] of [['position',this.position,gl.FLOAT,false],['color',this.color,gl.UNSIGNED_BYTE,true]]){
      const loc=gl.getAttribLocation(this.program,name);gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,type,normalized,0,0);
    }
    const u=name=>gl.getUniformLocation(this.program,name);
    gl.uniform3fv(u('center'),this.center);gl.uniform2fv(u('angles'),this.angles);gl.uniform2fv(u('pan'),this.pan);
    gl.uniform1f(u('pointSize'),this.pointSize);gl.uniform1f(u('radius'),this.radius);gl.uniform1f(u('zoom'),this.zoom);gl.uniform1f(u('aspect'),w/h);
    gl.uniform1i(u("roundPoints"),1);gl.drawArrays(gl.POINTS,0,this.count);
    if(this.lineCount || this.cameraLineCount || this.cameraPointCount){
      // Camera overlays stay visible when the reconstructed room occludes them.
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1i(u("roundPoints"),0);
      if(this.lineCount)gl.drawArrays(gl.LINE_STRIP,this.count,this.lineCount);
      if(this.cameraLineCount)gl.drawArrays(gl.LINES,this.count+this.lineCount,this.cameraLineCount);
      gl.uniform1i(u("roundPoints"),1);gl.uniform1f(u("pointSize"),4*ratio);
      if(this.lineCount)gl.drawArrays(gl.POINTS,this.count,this.lineCount);
      gl.uniform1f(u("pointSize"),11*ratio);
      if(this.cameraPointCount)gl.drawArrays(gl.POINTS,this.count+this.lineCount+this.cameraLineCount,this.cameraPointCount);
    }
  }
}
function cameraOverlay(cameras,index,size){
  const pose=cameras[index].camera_to_world;
  const origin=pose.slice(0,3).map(row=>row[3]);
  const corners=[[-.7,-.5,1],[.7,-.5,1],[.7,.5,1],[-.7,.5,1]].map(point=>
    pose.slice(0,3).map(row=>row[3]+point.reduce((sum,value,i)=>sum+value*size*row[i],0)));
  const lines=[];
  for(let i=0;i<4;i++)lines.push(...origin,...corners[i],...corners[i],...corners[(i+1)%4]);
  return {trajectory:cameras.flatMap(camera=>camera.camera_to_world.slice(0,3).map(row=>row[3])),camera_lines:lines,camera_points:origin};
}
async function readExperiment(name){
  if(location.protocol==='file:')return new Promise((resolve,reject)=>{
    const script=document.createElement('script');script.src='static/data/experiments/'+name+'.js';
    script.onload=()=>resolve(window.robust3rExperiments[name]);script.onerror=()=>reject(new Error('Could not load experiment data.'));
    document.head.appendChild(script);
  });
  const r=await fetch('static/data/experiments/'+name+'.json');if(!r.ok)throw new Error('Could not load experiment data.');return r.json();
}
document.querySelectorAll("[data-load]").forEach(button=>{button.disabled=false;});

const finalShowcase = document.getElementById("final-showcase");
finalShowcase.querySelector("[data-load]").addEventListener("click", async () => {
  const button = finalShowcase.querySelector("[data-load]");
  button.disabled = true;
  try {
    const data = await readExperiment("outage-final");
    const view = new CloudView(finalShowcase.querySelector("canvas"));
    view.pointSize = 4;
    view.center = data.bounds.center; view.radius = data.bounds.radius;
    const frameSlider=finalShowcase.querySelector("[data-camera-frame]");
    const showCameras=finalShowcase.querySelector("[data-show-cameras]");
    frameSlider.max=String(data.cameras.length);frameSlider.value=String(data.cameras.length);
    function updateCamera(){
      const index=Number(frameSlider.value)-1,camera=data.cameras[index];
      view.set({...data,...(showCameras.checked?cameraOverlay(data.cameras,index,data.camera_size):{})},true);
      finalShowcase.querySelector("[data-camera-label]").textContent=`View ${camera.view} / ${data.cameras.length} · ${camera.rgb_available?camera.view>30?"RGB restored":"RGB available":"RGB withheld"}`;
    }
    frameSlider.addEventListener("input",updateCamera);showCameras.addEventListener("change",updateCamera);
    updateCamera();
    finalShowcase.querySelector("[data-interactive]").hidden = false;
    function fitFinalView() {
      view.reset(); view.angles = [0, -.08];
      view.zoom = .95 * Math.min(1, view.canvas.clientWidth / Math.max(view.canvas.clientHeight, 1));
      view.draw();
    }
    fitFinalView();
    finalShowcase.querySelectorAll("[data-angle]").forEach(button => button.addEventListener("click", () => {
      view.angles = [Number(button.dataset.angle), -.08]; view.draw();
    }));
    finalShowcase.querySelector("[data-reset-view]").addEventListener("click", fitFinalView);
    button.hidden = true;
    finalShowcase.querySelector("[role=status]").textContent = "";
  } catch (error) {
    button.disabled = false;
    finalShowcase.querySelector("[role=status]").textContent = error.message;
  }
});
