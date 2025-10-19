
import './App.css';


import React, { useState, useRef, useEffect } from "react";

export default function App() {
  const [imgA, setImgA] = useState(null);
  const [imgB, setImgB] = useState(null);
  const [previewA, setPreviewA] = useState(null);
  const [previewB, setPreviewB] = useState(null);
  const [loadingModel, setLoadingModel] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [mobilenetModel, setMobilenetModel] = useState(null);
  const [results, setResults] = useState(null);
  const [weights, setWeights] = useState({
    embedding: 0.6,
    phash: 0.25,
    pixel: 0.15,
  });
  const canvasARef = useRef(null);
  const canvasBRef = useRef(null);
  const heatmapRef = useRef(null);

  useEffect(() => {
    // lazy-load mobilenet
    let cancelled = false;
    async function loadModel() {
      setLoadingModel(true);
      try {
        const tf = await import('@tensorflow/tfjs');
        const mobilenet = await import('@tensorflow-models/mobilenet');
        // set backend if available (browser default is fine)
        const model = await mobilenet.load({version:2, alpha:1.0});
        if (cancelled) return;
        setMobilenetModel(model);
        setModelLoaded(true);
      } catch (e) {
        console.error('Failed to load TF/MobileNet', e);
      } finally {
        setLoadingModel(false);
      }
    }
    loadModel();
    return () => { cancelled = true; };
  }, []);

  function handleFile(e, which) {
    const file = e.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    if (which === 'A') {
      setImgA(file);
      setPreviewA(url);
    } else {
      setImgB(file);
      setPreviewB(url);
    }
    setResults(null);
  }

  function drawToCanvas(imgUrl, canvas, size = 256) {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext('2d');
        // fill white
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0,0,size,size);
        // compute aspect-fit
        const ar = img.width / img.height;
        let w = size, h = size;
        if (ar > 1) { h = size / ar; } else { w = size * ar; }
        const x = (size - w)/2;
        const y = (size - h)/2;
        ctx.drawImage(img, x, y, w, h);
        resolve();
      };
      img.onerror = () => resolve();
      img.src = imgUrl;
    });
  }

  async function computeEmbedding(canvas) {
    if (!mobilenetModel) throw new Error('Model not loaded');
    // prepare tensor from canvas
    const tf = await import('@tensorflow/tfjs');
    const imgTensor = tf.browser.fromPixels(canvas).toFloat();
    const resized = tf.image.resizeBilinear(imgTensor, [224,224]);
    // mobilenet's preprocess: [-1,1]
    const offset = tf.scalar(127.5);
    const normalized = resized.sub(offset).div(offset);
    const batched = normalized.expandDims(0);
    // get embedding using intermediate activation
    // mobilenet model exposes infer(); get 'global_average' or the final logits
    let embedding;
    try {
      const embTensor = mobilenetModel.infer(batched, 'global_average');
      // flatten and to array
      const emb = await embTensor.data();
      embedding = Array.from(emb);
      embTensor.dispose();
    } catch (e) {
      // fallback to predict/infer without specifying
      const embTensor = mobilenetModel.infer(batched);
      const emb = await embTensor.data();
      embedding = Array.from(emb);
      embTensor.dispose();
    }
    imgTensor.dispose();
    resized.dispose();
    normalized.dispose();
    batched.dispose();
    return embedding;
  }

  function cosineSim(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i=0;i<a.length;i++){
      dot += a[i]*b[i];
      na += a[i]*a[i];
      nb += b[i]*b[i];
    }
    return dot / (Math.sqrt(na)*Math.sqrt(nb) + 1e-10);
  }

  // pHash implementation (simple): resize to 32x32 grayscale, DCT, top-left 8x8
  function imageDataToGrayscale(imgData, w, h) {
    const gray = new Float32Array(w*h);
    for (let i=0;i<w*h;i++){
      const r = imgData.data[i*4+0];
      const g = imgData.data[i*4+1];
      const b = imgData.data[i*4+2];
      gray[i] = 0.299*r + 0.587*g + 0.114*b;
    }
    return gray;
  }

  function dct2(f, N) {
    // naive 2D DCT-II implementation for NxN
    const F = new Float32Array(N*N);
    for (let u=0; u<N; u++){
      for (let v=0; v<N; v++){
        let sum = 0;
        for (let x=0; x<N; x++){
          for (let y=0; y<N; y++){
            sum += f[x*N+y] * Math.cos(((2*x+1)*u*Math.PI)/(2*N)) * Math.cos(((2*y+1)*v*Math.PI)/(2*N));
          }
        }
        let cu = u===0 ? Math.sqrt(1/N) : Math.sqrt(2/N);
        let cv = v===0 ? Math.sqrt(1/N) : Math.sqrt(2/N);
        F[u*N+v] = cu*cv*sum;
      }
    }
    return F;
  }

  async function computePHash(canvas) {
    const tmp = document.createElement('canvas');
    const size = 32;
    tmp.width = size; tmp.height = size;
    const ctx = tmp.getContext('2d');
    ctx.drawImage(canvas, 0,0,size,size);
    const imgData = ctx.getImageData(0,0,size,size);
    const gray = imageDataToGrayscale(imgData, size, size);
    const F = dct2(gray, size);
    // take top-left 8x8 ignoring DC at (0,0)
    const smallN = 8;
    const vals = [];
    for (let i=0;i<smallN;i++){
      for (let j=0;j<smallN;j++){
        if (i===0 && j===0) continue; // skip DC
        vals.push(F[i*size + j]);
      }
    }
    const median = vals.slice().sort((a,b)=>a-b)[Math.floor(vals.length/2)];
    // build 64-bit-ish hash (as array of bits)
    const bits = vals.map(v => v > median ? 1 : 0);
    return bits;
  }

  function hammingDistance(a,b){
    let d=0; for (let i=0;i<a.length;i++) if (a[i]!==b[i]) d++; return d;
  }

  function computePixelHeatmap(canvasA, canvasB, heatmapCanvas) {
    const w = canvasA.width, h = canvasA.height;
    const ctxA = canvasA.getContext('2d');
    const ctxB = canvasB.getContext('2d');
    const dataA = ctxA.getImageData(0,0,w,h);
    const dataB = ctxB.getImageData(0,0,w,h);
    const heat = heatmapCanvas.getContext('2d');
    heat.canvas.width = w; heat.canvas.height = h;
    const out = heat.createImageData(w,h);
    let mse = 0;
    for (let i=0;i<w*h;i++){
      const r = dataA.data[i*4+0] - dataB.data[i*4+0];
      const g = dataA.data[i*4+1] - dataB.data[i*4+1];
      const b = dataA.data[i*4+2] - dataB.data[i*4+2];
      const mag = Math.sqrt(r*r + g*g + b*b);
      mse += (r*r + g*g + b*b)/3;
      // map mag to heat color: simple red intensity
      const intensity = Math.min(255, Math.floor(mag));
      out.data[i*4+0] = intensity; // red
      out.data[i*4+1] = 0; // green
      out.data[i*4+2] = 255 - intensity; // blue
      out.data[i*4+3] = Math.min(200, Math.floor(intensity*1.1));
    }
    mse = mse / (w*h*255*255);
    heat.putImageData(out,0,0);
    // create blended overlay canvas
    return {mse};
  }

  function mapToPercent(sim) {
    // cosine similarity ranges [-1,1], map to [0,100]
    return Math.max(0, Math.round(((sim + 1)/2)*100));
  }

  async function runComparison() {
    if (!previewA || !previewB) {
      alert('Please upload both images');
      return;
    }
    setResults({status: 'running'});
    const canvasA = canvasARef.current;
    const canvasB = canvasBRef.current;
    const heatmapCanvas = heatmapRef.current;
    await drawToCanvas(previewA, canvasA, 256);
    await drawToCanvas(previewB, canvasB, 256);

    // pixel heatmap and MSE
    const {mse} = computePixelHeatmap(canvasA, canvasB, heatmapCanvas);
    const pixelSimilarity = Math.max(0, 1 - mse); // rough

    // pHash
    const bitsA = await computePHash(canvasA);
    const bitsB = await computePHash(canvasB);
    const ham = hammingDistance(bitsA, bitsB);
    const phashSim = 1 - (ham / bitsA.length);

    // embedding (deep perceptual)
    let embeddingSim = 0;
    if (modelLoaded && mobilenetModel) {
      try {
        const embA = await computeEmbedding(canvasA);
        const embB = await computeEmbedding(canvasB);
        const cos = cosineSim(embA, embB);
        embeddingSim = (cos + 1)/2; // map to [0,1]
      } catch (e) {
        console.warn('Embedding failed', e);
        embeddingSim = 0;
      }
    }

    // combine with weights
    const wE = weights.embedding, wP = weights.phash, wPx = weights.pixel;
    const combined = embeddingSim*wE + phashSim*wP + pixelSimilarity*wPx;
    const percent = Math.round(combined*100);

    setResults({
      status: 'done',
      embeddingSim, phashSim, pixelSimilarity, percent, ham, bitsLen: bitsA.length
    });
  }

  return (
    <div className="min-h-screen bg-gray-50 p-6 font-sans">
      <div className="max-w-5xl mx-auto bg-white shadow-lg rounded-2xl p-6">
        <h1 className="text-2xl font-bold mb-2">Image Similarity Explorer</h1>
        <p className="text-sm text-gray-600 mb-4">Upload any two images. The app computes multiple similarity signals (deep perceptual embeddings using MobileNet, perceptual hash, and pixel-level difference). Results are computed locally in your browser.</p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-medium text-gray-700">Image A</label>
            <input type="file" accept="image/*" onChange={(e)=>handleFile(e,'A')} className="mt-2" />
            {previewA && <img src={previewA} alt="A" className="mt-3 rounded-md border" style={{maxWidth: '100%'}} />}
          </div>
          <div>
            <label className="block text-xs font-medium text-gray-700">Image B</label>
            <input type="file" accept="image/*" onChange={(e)=>handleFile(e,'B')} className="mt-2" />
            {previewB && <img src={previewB} alt="B" className="mt-3 rounded-md border" style={{maxWidth: '100%'}} />}
          </div>
        </div>

        <div className="mt-4 flex items-center gap-3">
          <button onClick={runComparison} className="px-4 py-2 bg-blue-600 text-white rounded">Compute similarity</button>
          <div className="text-sm text-gray-600">Model: {loadingModel ? 'loading...' : modelLoaded ? 'MobileNet (in-browser)' : 'not available'}</div>
        </div>

        <div className="mt-6 grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="col-span-2">
            <div className="grid grid-cols-2 gap-4">
              <div>
                <h3 className="text-sm font-semibold">Canvas A</h3>
                <canvas ref={canvasARef} className="w-full border rounded mt-2" style={{background:'#fff'}}></canvas>
              </div>
              <div>
                <h3 className="text-sm font-semibold">Canvas B</h3>
                <canvas ref={canvasBRef} className="w-full border rounded mt-2" style={{background:'#fff'}}></canvas>
              </div>
            </div>

            <div className="mt-4">
              <h3 className="text-sm font-semibold">Pixel-difference heatmap (overlay)</h3>
              <div className="mt-2 relative border rounded overflow-hidden">
                <canvas ref={heatmapRef} className="w-full" style={{display:'block'}}></canvas>
              </div>
              <p className="text-xs text-gray-500 mt-2">Heatmap shows per-pixel difference intensity (red = different, blue = similar). Use this to see which regions differ most.</p>
            </div>
          </div>

          <div className="p-4 border rounded">
            <h3 className="text-lg font-semibold">Results & Explanation</h3>
            {results ? (
              results.status === 'running' ? <div className="mt-3 text-sm">Computing…</div> : (
                <div className="mt-3 text-sm">
                  <div className="text-3xl font-bold">{results.percent}%</div>
                  <div className="mt-2 text-xs text-gray-600">Overall similarity (weighted)</div>

                  <div className="mt-4">
                    <div className="text-sm font-medium">Breakdown</div>
                    <ul className="mt-2 text-sm space-y-2">
                      <li>Perceptual embedding (MobileNet): {Math.round(results.embeddingSim*100)}% — captures high-level semantic similarity (objects, scene, style).</li>
                      <li>Perceptual hash (pHash): {Math.round(results.phashSim*100)}% — captures overall structural/texture similarity; Hamming distance: {results.ham}/{results.bitsLen}.</li>
                      <li>Pixel-level similarity: {Math.round(results.pixelSimilarity*100)}% — low-level color/pixel agreement (sensitive to alignment/scale).</li>
                    </ul>
                  </div>

                  <div className="mt-4">
                    <div className="text-sm font-medium">Adjust weights</div>
                    <div className="mt-2 text-xs text-gray-600">Drag sliders to change how the three signals are combined into the final percentage.</div>
                    <div className="space-y-2 mt-3">
                      <div>
                        <label className="text-xs">Embedding weight: {weights.embedding}</label>
                        <input type="range" min="0" max="1" step="0.05" value={weights.embedding}
                          onChange={(e)=>{const v=parseFloat(e.target.value); setWeights(w=>({ ...w, embedding:v }));}}
                        />
                      </div>
                      <div>
                        <label className="text-xs">pHash weight: {weights.phash}</label>
                        <input type="range" min="0" max="1" step="0.05" value={weights.phash}
                          onChange={(e)=>{const v=parseFloat(e.target.value); setWeights(w=>({ ...w, phash:v }));}}
                        />
                      </div>
                      <div>
                        <label className="text-xs">Pixel weight: {weights.pixel}</label>
                        <input type="range" min="0" max="1" step="0.05" value={weights.pixel}
                          onChange={(e)=>{const v=parseFloat(e.target.value); setWeights(w=>({ ...w, pixel:v }));}}
                        />
                      </div>
                      <div className="text-xs text-gray-500">Tip: weights do not auto-normalize. After changing, click <b>Compute similarity</b> to re-evaluate with updated weights. Recommended: embedding (semantic) high for object-level matching.</div>
                    </div>
                  </div>

                </div>
              ))
            : (
              <div className="mt-3 text-xs text-gray-500">No results yet — upload two images and click Compute similarity.</div>
            )}

            <div className="mt-4 text-xs text-gray-400">All processing is performed locally in your browser. The app uses MobileNet for perceptual feature extraction; results are approximate and intended for exploration rather than cryptographic identity verification.</div>
          </div>
        </div>

        <div className="mt-6 text-sm text-gray-700">
          <h4 className="font-semibold">How it works (short)</h4>
          <ol className="list-decimal ml-5 mt-2 space-y-1">
            <li>MobileNet embedding compares images in a learned feature space — robust to minor changes in color/lighting and captures semantic similarity.</li>
            <li>pHash compares low-frequency DCT components — good for detecting similar structure and texture even with small transforms.</li>
            <li>Pixel-level MSE/heatmap shows exact per-pixel differences; useful to detect small edits or alignment issues.</li>
          </ol>
        </div>

      </div>

      <div className="max-w-5xl mx-auto mt-4 text-xs text-gray-500">Source: This component runs fully in-browser using TensorFlow.js and standard JS image processing. You can drop it into any React project. Want a backend version (server GPU, FaceNet, or more advanced visualizations like Grad-CAM)? Ask and I will provide a server design and API routes.</div>
    </div>
  );
}


