// Browser-only MedMinistral. Only model artifacts are fetched. The page never
// needs access credentials, an inference service or user-provided URLs.
const modelID = 'mistralai/Ministral-3-3B-Instruct-2512-ONNX';
const revision = '70cdb6cc25c5aef29d01975fdc85a72f3f19b6a4';
const upstream = `https://huggingface.co/${modelID}/resolve/${revision}/`;
const adapter = 'https://huggingface.co/andrewslabmd/MedMinistral-3B/resolve/main/browser/decoder-6250.onnx';
const graphFile = 'onnx/decoder_model_merged_q4f16.onnx';
const digest = '2b001ef3f058c174cb6613c9eee4eda76bb672cfd2cf8248c52d1681734c5b09';
const lengths = {
  "config.json": 3077,
  "generation_config.json": 161,
  "onnx/decoder_model_merged_q4f16.onnx": 49847341,
  "onnx/decoder_model_merged_q4f16.onnx_data": 1996158976,
  "onnx/embed_tokens_fp16.onnx": 637,
  "onnx/embed_tokens_fp16.onnx_data": 805306368,
  "onnx/vision_encoder_fp16.onnx": 248210,
  "onnx/vision_encoder_fp16.onnx_data": 840167424,
  "preprocessor_config.json": 725,
  "processor_config.json": 976,
  "tokenizer.json": 12603042,
  "tokenizer_config.json": 213662
};
const total = Object.values(lengths).reduce((a,b)=>a+b,0);
let loaded;
let active = false;

export async function checkSupport() {
  if (!globalThis.isSecureContext || !navigator.gpu)
    throw Error('Use a WebGPU browser over HTTPS or localhost. Try current Chrome with hardware acceleration enabled.');
  const gpu = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!gpu || !gpu.features.has('shader-f16'))
    throw Error('This browser needs a GPU with 16-bit shader support. Try current Chrome on a recent desktop.');
  if (gpu.limits.maxBufferSize < 805306368 || gpu.limits.maxStorageBufferBindingSize < 805306368)
    throw Error('The GPU buffer limit is too small for this model. Try a desktop with a larger GPU.');
  return true;
}

async function imageData(blob) {
  if (!(blob instanceof Blob) || !blob.size || blob.size > 10 * 1024 ** 2)
    throw Error('Choose an image of 10 MB or less.');
  const magic = new Uint8Array(await blob.slice(0,12).arrayBuffer());
  const text = String.fromCharCode(...magic);
  if (!(text.startsWith('\xff\xd8\xff') || text.startsWith('\x89PNG\r\n\x1a\n') ||
        (text.startsWith('RIFF') && text.endsWith('WEBP'))))
    throw Error('Choose a JPEG, PNG or WebP image.');
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    throw Error('The image could not be opened. Try a different JPEG, PNG or WebP file.');
  }
  try {
    if (bitmap.width * bitmap.height > 16e6)
      throw Error('Choose an image of 16 megapixels or less.');
    const ratio = Math.min(1, 768 / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(bitmap.width * ratio));
    canvas.height = Math.max(1, Math.round(bitmap.height * ratio));
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return ctx.getImageData(0, 0, canvas.width, canvas.height);
  } finally {
    bitmap.close();
  }
}

async function initialize(report, options) {
  await checkSupport();
  report('Preparing MedMinistral…');
  const { AutoProcessor, AutoModelForImageTextToText, RawImage, env } =
    await import('./transformers-4.3.2.min.js');
  // Cache the adapted graph under a separate name, never under a vanilla
  // Transformers cache. The immutable base files use their original revision.
  env.allowLocalModels = false;
  env.remotePathTemplate = `{model}/resolve/${revision}/`;
  env.useBrowserCache = options.cache !== false && typeof caches !== 'undefined';
  env.cacheKey = 'medministral-6250-' + digest.slice(0,12);
  env.backends.onnx.wasm.numThreads = 1;
  const origin = new URL(options.baseURL || upstream, document.baseURI);
  const tuned = new URL(options.adapterURL || adapter, document.baseURI);
  const runtime = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort-wasm-simd-threaded.asyncify.';
  const transport = {credentials:'omit', referrerPolicy:'no-referrer'};
  // Verify the adaptation before requesting several GB of base weights.
  report('Loading MedMinistral…');
  const key = upstream + graphFile;
  const cache = env.useBrowserCache ? await caches.open(env.cacheKey).catch(()=>null) : null;
  let graph;
  try {
    graph = (await cache?.match(key)) ?? await fetch(tuned, {...transport,credentials:'same-origin'});
    if (!graph.ok) throw Error();
  } catch {
    throw Object.assign(Error('This preview cannot access the model.'), {code:'MODEL_ACCESS'});
  }
  let bytes = await graph.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, b=>b.toString(16).padStart(2,'0')).join('') !== digest) {
    await cache?.delete(key);
    throw Error('The MedMinistral download failed verification. No inference ran.');
  }
  const graphLength = String(bytes.byteLength);
  env.fetch = async (url, init = {}) => {
    const requested = String(url);
    if (requested === runtime+'mjs' || requested === runtime+'wasm')
      return fetch(requested, transport);
    if (!requested.startsWith(upstream)) throw Error('Unexpected model resource.');
    const file = requested.slice(upstream.length);
    // Transformers requests byte zero for metadata. Avoid transferring full
    // model shards on servers that ignore Range requests.
    const metadata = new Headers(init.headers).has('Range') || init.method === 'HEAD';
    if (!Object.hasOwn(lengths,file)) return new Response(null,{status:404});
    if (metadata) return new Response(null,{headers:{'content-length':String(lengths[file])}});
    if (file === graphFile) return new Response(bytes,{headers:{'content-length':graphLength}});
    return fetch(new URL(file, origin), transport);
  };
  const sizes = new Map();
  let last = -1;
  function progress_callback(e) {
    if (e.status !== 'progress' || !Number.isFinite(e.loaded)) return;
    sizes.set(e.file, e.loaded);
    const bytes = Array.from(sizes.values()).reduce((a,b)=>a+b,0);
    const pct = Math.min(100, Math.round(100 * bytes / total));
    if (pct > last) {
      last = pct;
      report(pct === 100 ? 'Preparing MedMinistral…' : `Loading MedMinistral · ${pct}%`, pct);
    }
  }
  const config = { revision, progress_callback };
  const processor = await AutoProcessor.from_pretrained(modelID, config);
  const model = await AutoModelForImageTextToText.from_pretrained(modelID, {
    ...config,
    device:'webgpu',
    dtype: {decoder_model_merged:'q4f16', embed_tokens:'fp16', vision_encoder:'fp16'}
  });
  bytes = null;
  return { processor, model, RawImage };
}

/** Run one independent question. Pass a File or Blob, never a URL. */
export async function ask(imageBlob, question, onStatus = () => {}, options = {}) {
  if (active) throw Error('Wait for the current answer before starting another.');
  if (typeof question !== 'string' || !question.trim() || question.length > 800)
    throw Error('Enter a question of 1 to 800 characters.');
  if (/\[\/?(?:IMG(?:_BREAK|_END)?|INST|SYSTEM_PROMPT)\]/i.test(question))
    throw Error('Remove reserved image or instruction markers from the question.');
  active = true;
  try {
    const pixels = await imageData(imageBlob);
    const { model, processor, RawImage } = loaded ??= await initialize(onStatus, options);
    onStatus('Reading the image on this device…');
    const image = new RawImage(pixels.data,pixels.width,pixels.height,4).convert(3);
    // The upstream chat template inserts Le Chat instructions if the system
    // role is absent. Frame custom questions with the model's delimiters only.
    const chat = options.benchmarkSystem
      ? processor.apply_chat_template([
          {role:'system',content:[{type:'text',text:options.benchmarkSystem}]},
          {role:'user',content:[{type:'image'},{type:'text',text:question}]}
        ])
      : `<s>[INST][IMG]${question}[/INST]`;
    const inputs = await processor(image, chat, {add_special_tokens:false});
    const outputs = await model.generate({...inputs, do_sample:false, max_new_tokens:192});
    const answer = processor.batch_decode(outputs.slice(null,[inputs.input_ids.dims.at(-1),null]), {
      skip_special_tokens:true
    })[0].trim();
    if (!answer) throw Error('The model returned an empty answer. Try a more specific question.');
    onStatus('Complete');
    return answer;
  } finally {
    active = false;
  }
}
