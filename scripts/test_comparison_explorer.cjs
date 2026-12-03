const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {TextDecoder} = require("node:util");

const source = fs.readFileSync(path.join(__dirname, "../static/js/comparison-explorer.js"), "utf8");
const context = vm.createContext({TextDecoder});
vm.runInContext(source.slice(0, source.indexOf("class ComparisonPointView")) +
  "\nglobalThis.api={parseComparisonPLY,comparisonCameraMatrix};", context);
const {parseComparisonPLY, comparisonCameraMatrix} = context.api;
const arrayBuffer = b => b.buffer.slice(b.byteOffset, b.byteOffset+b.byteLength);
const header = Buffer.from("ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n");
const fixture = Buffer.concat([header, Buffer.alloc(15)]);
fixture.writeFloatLE(1.25, header.length);
fixture.writeFloatLE(-2.5, header.length+4);
fixture.writeFloatLE(3, header.length+8);
Buffer.from([90,120,255]).copy(fixture,header.length+12);
const cloud = parseComparisonPLY(arrayBuffer(fixture));
assert.equal(cloud.count, 1);
// Aligned video coordinates must survive parsing without another axis conversion.
assert.deepEqual(Array.from(cloud.positions), [1.25,-2.5,3]);
assert.deepEqual(Array.from(cloud.colors), [90,120,255]);
assert.throws(()=>parseComparisonPLY(arrayBuffer(fixture.subarray(0,-1))), /Invalid/);
assert.throws(()=>parseComparisonPLY(arrayBuffer(Buffer.from("invalid"))), /Invalid/);
const invalid = Buffer.from(fixture);
invalid.writeFloatLE(NaN,header.length);
assert.throws(()=>parseComparisonPLY(arrayBuffer(invalid)), /Invalid/);

const data = {target:[0,0,3],up:[0,-1,0],horizontal_fov_degrees:64,cameras:[
  {eye:[0,0,0],basis:[[1,0,0],[0,1,0],[0,0,1]]},
  {eye:[2,0,3],basis:[[0,0,-1],[0,1,0],[1,0,0]]}
]};
function project(matrix,point) {
  const p=[...point,1];
  const clip=[0,1,2,3].map(row=>p.reduce((sum,value,col)=>sum+value*matrix[col*4+row],0));
  return clip.slice(0,3).map(value=>value/clip[3]);
}
const close=(a,b)=>a.forEach((value,i)=>assert(Math.abs(value-b[i])<1e-6,`${a} != ${b}`));
const fx=1/Math.tan(64*Math.PI/360);
for (const aspect of [.8,4/3]) {
  for (const [frame,point,q] of [[0,[.5,.4,3],[.5,.4,3]], [1,[.2,.3,3.8],[.8,.3,1.8]]]) {
    const state={angles:[0,0],pan:[0,0],zoom:1,frame};
    const matrix=comparisonCameraMatrix(data,state,aspect);
    close(project(matrix,point), [fx*q[0]/q[2],-fx*aspect*q[1]/q[2],1-.2/q[2]]);
  }
  const state={angles:[.45,-.3],pan:[.2,-.3],zoom:1.7,frame:1};
  const projected=project(comparisonCameraMatrix(data,state,aspect),data.target);
  close(projected.slice(0,2),state.pan);
}
console.log("Binary cloud parsing, malformed data, unchanged aligned axes, video-camera projection and orbit pivot checks passed.");
