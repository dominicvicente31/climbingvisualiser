// The trained actor network as plain weights (climber.weights.json, written by
// training/climb/export_onnx.py), run with a tiny forward pass: no onnxruntime, no wasm download.
// It is the same network as climber.onnx; export checks the two agree to ~5e-6.

export interface MlpLayerJson {
  in: number;
  out: number;
  act: 'tanh' | 'linear';
  /** float32 little-endian, row-major [out, in], base64 */
  w: string;
  b: string;
}

export interface MlpWeightsJson {
  format: 'mlp-v1';
  spec_version: number;
  obs_dim: number;
  n_actions: number;
  layers: MlpLayerJson[];
}

interface Layer {
  inN: number;
  outN: number;
  tanh: boolean;
  w: Float32Array;
  b: Float32Array;
}

function decodeF32(b64: string, n: number): Float32Array {
  const bin = atob(b64);
  if (bin.length !== n * 4) throw new Error(`expected ${n} floats, got ${bin.length / 4}`);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer); // little-endian, like every browser
}

export class Mlp {
  private layers: Layer[];

  constructor(json: MlpWeightsJson) {
    if (json.format !== 'mlp-v1') throw new Error(`unknown weights format ${json.format}`);
    this.layers = json.layers.map((l) => ({
      inN: l.in,
      outN: l.out,
      tanh: l.act === 'tanh',
      w: decodeF32(l.w, l.in * l.out),
      b: decodeF32(l.b, l.out),
    }));
    for (let i = 1; i < this.layers.length; i++) {
      if (this.layers[i].inN !== this.layers[i - 1].outN) throw new Error('layer sizes do not chain');
    }
  }

  /** logits = W_n(...tanh(W_1 x + b_1)...) + b_n */
  forward(x: ArrayLike<number>): Float32Array {
    let h: ArrayLike<number> = x;
    for (const L of this.layers) {
      const y = new Float32Array(L.outN);
      for (let o = 0; o < L.outN; o++) {
        let s = L.b[o];
        const row = o * L.inN;
        for (let i = 0; i < L.inN; i++) s += L.w[row + i] * h[i];
        y[o] = L.tanh ? Math.tanh(s) : s;
      }
      h = y;
    }
    return h as Float32Array;
  }
}
