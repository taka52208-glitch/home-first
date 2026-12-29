// Optional photo model. Loaded only when a photo is chosen; the photo never leaves the device.
import { F, walk } from "./core.js";
const N = 224, MU = [.485, .456, .406], SD = [.229, .224, .225], here = f => new URL(f, import.meta.url).href;
let ready;
const load = () => ready ||= (async () => {
  const [ort, m] = await Promise.all([import("./vendor/ort.wasm.bundle.min.mjs"), fetch(here("photo_model.json")).then(r => { if (!r.ok) throw Error("model " + r.status); return r.json(); })]);
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = { wasm: here("vendor/ort-wasm-simd-threaded.wasm") };
  return { ort, m, s: await ort.InferenceSession.create(here("vendor/dinov2-small-int8.onnx"), { executionProviders: ["wasm"] }) };
})().catch(e => { ready = null; throw e; });
// photo -> the 24 numbers the trees read
export async function readPhoto(file) {
  const img = await createImageBitmap(file, { imageOrientation: "from-image" }), { ort, m, s } = await load();
  const c = Object.assign(document.createElement("canvas"), { width: N, height: N }), g = c.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "#fff"; g.fillRect(0, 0, N, N); g.imageSmoothingQuality = "high"; g.drawImage(img, 0, 0, N, N); img.close();
  const px = g.getImageData(0, 0, N, N).data, x = new Float32Array(3 * N * N);
  for (let i = 0; i < N * N; i++) for (let k = 0; k < 3; k++) x[k * N * N + i] = (px[4 * i + k] / 255 - MU[k]) / SD[k];
  const e = (await s.run({ pixel_values: new ort.Tensor("float32", x, [1, 3, N, N]) })).last_hidden_state.data;
  return { trees: m.trees, z: m.w.map((r, j) => r.reduce((a, w, i) => a + w * e[i], m.b[j])) };
}
export function predictPhoto(p, { trees, z }) { const x = [...F.map(f => p[f]), ...z]; return 1 / (1 + Math.exp(-trees.reduce((a, t) => a + walk(t, x), 0))); }
