// Rasteriser + int8 CNN forward pass. Mirrors rasterize() and Folded in train/train.py.
// Runs both on the page and inside a Web Worker.
function createNet(model) {
  const S = model.size, PAD = model.pad, RADIUS = model.radius;
  const bin = atob(model.data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  let off = 0;
  const layers = model.layers.map(({ shape }) => {
    const n = shape.reduce((a, b) => a * b, 1), out = shape[0], per = n / out;
    const q = new Int8Array(bytes.buffer, off, n); off += n;
    const scale = new Float32Array(bytes.buffer.slice(off, off + 4 * out)); off += 4 * out;
    const b = new Float32Array(bytes.buffer.slice(off, off + 4 * out)); off += 4 * out;
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) w[i] = q[i] * scale[(i / per) | 0];
    return { shape, w, b };
  });

  // strokes: [[[x, y], ...], ...] in any unit; the bounding box is fitted to the image.
  function rasterize(strokes) {
    const img = new Float32Array(S * S);
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const s of strokes) for (const [x, y] of s) {
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    if (x0 === Infinity) return img;
    const scale = (S - 2 * PAD) / Math.max(x1 - x0, y1 - y0, 1);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, reach = RADIUS + 0.5;
    for (const s of strokes) {
      for (let k = 0; k < Math.max(s.length - 1, 1); k++) {
        const p = s[k], q = s[Math.min(k + 1, s.length - 1)];
        const ax = (p[0] - cx) * scale + S / 2, ay = (p[1] - cy) * scale + S / 2;
        const bx = (q[0] - cx) * scale + S / 2, by = (q[1] - cy) * scale + S / 2;
        const dx = bx - ax, dy = by - ay, l2 = Math.max(dx * dx + dy * dy, 1e-12);
        const left = Math.max(0, Math.floor(Math.min(ax, bx) - reach));
        const right = Math.min(S - 1, Math.ceil(Math.max(ax, bx) + reach));
        const top = Math.max(0, Math.floor(Math.min(ay, by) - reach));
        const bottom = Math.min(S - 1, Math.ceil(Math.max(ay, by) + reach));
        for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
          const px = x + 0.5 - ax, py = y + 0.5 - ay;
          const t = Math.max(0, Math.min(1, (px * dx + py * dy) / l2));
          const v = Math.min(1, reach - Math.hypot(px - t * dx, py - t * dy));
          if (v > img[y * S + x]) img[y * S + x] = v;
        }
      }
    }
    return img;
  }

  // 3x3 convolution (zero padding) + bias + ReLU
  function conv(a, side, layer) {
    const [co, ci] = layer.shape, w = layer.w, n = side * side, W = side + 2;
    const pad = new Float32Array(ci * W * W), out = new Float32Array(co * n);
    for (let c = 0; c < ci; c++) for (let y = 0; y < side; y++)
      pad.set(a.subarray(c * n + y * side, c * n + (y + 1) * side), c * W * W + (y + 1) * W + 1);
    for (let o = 0; o < co; o++) {
      const dst = out.subarray(o * n, (o + 1) * n);
      dst.fill(layer.b[o]);
      for (let c = 0; c < ci; c++) {
        const k = (o * ci + c) * 9;
        const w0 = w[k], w1 = w[k + 1], w2 = w[k + 2], w3 = w[k + 3], w4 = w[k + 4];
        const w5 = w[k + 5], w6 = w[k + 6], w7 = w[k + 7], w8 = w[k + 8];
        let d = 0;
        for (let y = 0; y < side; y++) {
          let i = c * W * W + y * W;
          for (let x = 0; x < side; x++, i++, d++) {
            dst[d] += w0 * pad[i] + w1 * pad[i + 1] + w2 * pad[i + 2]
              + w3 * pad[i + W] + w4 * pad[i + W + 1] + w5 * pad[i + W + 2]
              + w6 * pad[i + 2 * W] + w7 * pad[i + 2 * W + 1] + w8 * pad[i + 2 * W + 2];
          }
        }
      }
      for (let i = 0; i < n; i++) if (dst[i] < 0) dst[i] = 0;
    }
    return out;
  }

  function pool(a, channels, side) {
    const h = side >> 1, out = new Float32Array(channels * h * h);
    for (let c = 0; c < channels; c++) for (let y = 0; y < h; y++) for (let x = 0; x < h; x++) {
      const i = c * side * side + 2 * y * side + 2 * x;
      out[c * h * h + y * h + x] = Math.max(a[i], a[i + 1], a[i + side], a[i + side + 1]);
    }
    return out;
  }

  function dense(a, layer, relu) {
    const [no, ni] = layer.shape, out = new Float32Array(no);
    for (let o = 0; o < no; o++) {
      let v = layer.b[o];
      for (let i = 0; i < ni; i++) v += layer.w[o * ni + i] * a[i];
      out[o] = relu && v < 0 ? 0 : v;
    }
    return out;
  }

  // taps, if given, receives the real activations after each block and the hidden dense layer
  function forward(img, taps) {
    let a = img, side = S, li = 0;
    for (const group of model.channels) {
      let c = 0;
      for (const ch of group) { a = conv(a, side, layers[li++]); c = ch; }
      a = pool(a, c, side);
      side >>= 1;
      if (taps) taps.push({ data: a, channels: c, side });
    }
    const hidden = dense(a, layers[li], true);
    if (taps) taps.push({ data: hidden, channels: hidden.length, side: 1 });
    return dense(hidden, layers[li + 1], false);
  }

  function softmax(z) {
    const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / sum);
  }

  return { rasterize, forward, softmax };
}
