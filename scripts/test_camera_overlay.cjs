const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const draws=[],uploads=[];
const constants={VERTEX_SHADER:35633,FRAGMENT_SHADER:35632,COMPILE_STATUS:35713,LINK_STATUS:35714,
  ARRAY_BUFFER:34962,STATIC_DRAW:35044,FLOAT:5126,UNSIGNED_BYTE:5121,DEPTH_TEST:2929,
  COLOR_BUFFER_BIT:16384,DEPTH_BUFFER_BIT:256,POINTS:0,LINES:1,LINE_STRIP:3};
const gl=new Proxy(constants,{get(target,key){
  if(key in target)return target[key];
  if(key==="getShaderParameter" || key==="getProgramParameter")return ()=>true;
  if(key==="getUniformLocation")return (_program,name)=>name;
  if(key==="getAttribLocation")return ()=>0;
  if(key==="drawArrays")return (...args)=>draws.push(args);
  if(key==="bufferData")return (_target,data)=>uploads.push(data.length);
  return ()=>({});
}});
const context=vm.createContext({devicePixelRatio:1,ResizeObserver:class {observe() {}}});
const source=fs.readFileSync(path.join(__dirname,"../static/js/experiments.js"),"utf8");
vm.runInContext(source.slice(0,source.indexOf("async function readExperiment"))+"\nglobalThis.api={CloudView,cameraOverlay};",context);
const {CloudView,cameraOverlay}=context.api;
const cameras=[{camera_to_world:[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
               {camera_to_world:[[0,0,1,4],[0,1,0,5],[-1,0,0,6],[0,0,0,1]]}];
const overlay=cameraOverlay(cameras,1,2);
assert.deepEqual(Array.from(overlay.trajectory),[0,0,0,4,5,6]);
assert.deepEqual(Array.from(overlay.camera_points),[4,5,6]);
assert.deepEqual(Array.from(overlay.camera_lines.slice(0,6)),[4,5,6,6,4,7.4]);
assert.equal(overlay.camera_lines.length,48);

const canvas={getContext:()=>gl,addEventListener(){},clientWidth:800,clientHeight:400};
const view=new CloudView(canvas);
const cloud={positions:[0,0,1],colors:[90,120,255]};
view.set({...cloud,...overlay});
assert.deepEqual(uploads,[60,60]);
assert(draws.some(call=>call[0]===gl.LINES && call[1]===3 && call[2]===16));
assert(draws.some(call=>call[0]===gl.POINTS && call[1]===19 && call[2]===1));
draws.length=0;uploads.length=0;
view.set(cloud,true);
assert.deepEqual(uploads,[3,3]);
assert.deepEqual(draws,[[gl.POINTS,0,1]]);

if(process.argv[2]){
  const data=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
  assert.equal(data.cameras.length,40);
  for(let i=0;i<40;i++){
    const current=cameraOverlay(data.cameras,i,data.camera_size);
    assert(current.camera_lines.every(Number.isFinite));
    assert.deepEqual(Array.from(current.camera_points),data.cameras[i].camera_to_world.slice(0,3).map(row=>row[3]));
  }
}
console.log("Camera orientation, trajectory, overlay buffers, overlay toggle and actual exported pose checks passed.");
