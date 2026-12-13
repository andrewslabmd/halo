# MedMinistral local inference

Serve this directory under browser/. The Space also serves decoder-6250.onnx from this directory. Other deployments fetch the graph from the adapter repository. Use a secure origin (HTTPS or localhost). Call only after the visitor confirms the approximately 3.7 GB initial download. The browser needs WebGPU, shader-f16 and sufficient memory. Only model assets and runtime code are fetched. No prompt, uploaded image or answer leaves the page through the inference module.

```js
import { ask, checkSupport } from './browser/demo.js';
await checkSupport();
const reply = await ask(imageBlob, question, message => {
  progress.textContent = message;
}, { adapterURL: new URL('./browser/decoder-6250.onnx', document.baseURI) });
output.textContent = reply;
```

For an unedited example, the demo uses the recorded system message and full task question from the evaluation. Edited questions, new questions and uploads use the image and question alone. Each request is independent. The return value is the decoded completion. The page can display the contents of an answer object as readable text. One independent request at a time. JPEG, PNG and WebP files up to 10 MiB and 16 megapixels, resized to a maximum side of 768 pixels. Maximum 800 question characters and 192 generated tokens. The browser can cache weights under medministral-6250-2b001ef3f058. The live demo uses quantization and browser image processing, so its responses may differ from the scored BF16 runs.

## Build the adapted graph

The export uses the unchanged public external tensors from [Ministral 3 3B Instruct ONNX](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/tree/70cdb6cc25c5aef29d01975fdc85a72f3f19b6a4). It injects 182 FP16 LoRA branches, each computing x Aᵀ (2 Bᵀ) added to a quantized projection. All 364 checkpoint tensors must be consumed. The script checks both input hashes. Versions used here were Python 3.12, onnx 1.23.2 and numpy 2.5.5.

```sh
curl -fsSL https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-ONNX/resolve/70cdb6cc25c5aef29d01975fdc85a72f3f19b6a4/onnx/decoder_model_merged_q4f16.onnx -o base.onnx
python export.py base.onnx /path/to/MedMinistral-3B decoder-6250.onnx
```

The adapted graph is 49,847,341 bytes. SHA-256 is 2b001ef3f058c174cb6613c9eee4eda76bb672cfd2cf8248c52d1681734c5b09. The module checks the digest before fetching base weights. No hosted inference fallback. Transformers.js 4.3.2 is bundled locally. ONNX Runtime Web 1.31.0-dev.20260914-8d85527a0 loads its runtime files from jsDelivr. Retain both license texts beside demo.js.
