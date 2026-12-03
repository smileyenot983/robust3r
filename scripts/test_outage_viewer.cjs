// Run with Node.js. Optional PLY paths verify compatibility with saved results.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {TextDecoder} = require("node:util");

const context = vm.createContext({TextDecoder});
vm.runInContext(fs.readFileSync(path.join(__dirname, "outage_viewer.js"), "utf8") +
  "\nglobalThis.api = {parsePLY, OutageCloudView};", context);
const {parsePLY, OutageCloudView} = context.api;
const arrayBuffer = buffer => buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset+buffer.byteLength);

const header = Buffer.from("ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n");
const fixture = Buffer.concat([header, Buffer.alloc(15)]);
fixture.writeFloatLE(1.25, header.length);
fixture.writeFloatLE(-2.5, header.length+4);
fixture.writeFloatLE(3, header.length+8);
Buffer.from([90, 120, 255]).copy(fixture, header.length+12);
const cloud = parsePLY(arrayBuffer(fixture));
assert.equal(cloud.count, 1);
assert.deepEqual(Array.from(cloud.positions), [1.25, 2.5, -3]);
assert.deepEqual(Array.from(cloud.colors), [90, 120, 255]);
assert.throws(() => parsePLY(arrayBuffer(fixture.subarray(0, -1))), /incomplete/);
assert.throws(() => parsePLY(arrayBuffer(Buffer.from("invalid file"))), /header/);
const invalid = Buffer.from(fixture);
invalid.writeFloatLE(NaN, header.length);
assert.throws(() => parsePLY(arrayBuffer(invalid)), /non-finite/);

// Loading can finish after the user switches to a hidden video tab. The camera
// must retain a positive scale when that canvas has no layout dimensions.
const view = Object.create(OutageCloudView.prototype);
view.canvas = {clientWidth: 0, clientHeight: 0};
view.aspect = 1.5;
view.reset();
assert(view.zoom > 0);
view.zoomBy(1e9); assert.equal(view.zoom, 100);
view.zoomBy(1e-12); assert.equal(view.zoom, .02);

// Outlier-resistant fitting must retain the full cloud and its original colors.
view.gl = {bindBuffer() {}, bufferData() {}};
view.buffers = [null, null]; view.draw = () => {};
const positions = new Float32Array(3000), colors = new Uint8Array(3000).fill(90);
for (let i = 0; i < positions.length; i++) positions[i] = (i%21)-10;
positions[2999] = 100000;
view.set({positions, colors, count: 1000});
assert.equal(view.count, 1000);
assert(Math.abs(positions[0]) < 2);
assert(positions[2999] > 1000);
assert(colors.every(value => value === 90));
assert(view.zoom > 0);

for (const filename of process.argv.slice(2)) {
  const buffer = fs.readFileSync(filename);
  const saved = parsePLY(arrayBuffer(buffer));
  const count = Number(buffer.subarray(0, 250).toString().match(/element vertex (\d+)/)[1]);
  assert.equal(saved.count, count);
  assert.equal(saved.positions.length, count*3);
  assert.equal(saved.colors.length, count*3);
  const originalColors = saved.colors.slice();
  view.set(saved);
  assert.equal(view.count, count);
  assert(saved.positions.every(Number.isFinite));
  assert.deepEqual(saved.colors, originalColors);
  console.log(`Loaded and fitted full saved cloud: ${count.toLocaleString()} points (${filename})`);
}
console.log("PLY loading, malformed data, hidden-canvas camera and outlier fitting checks passed.");
