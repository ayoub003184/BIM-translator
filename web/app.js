/* Browser-local BIMT demo. The model and the 1662-D preprocessing contract are
 * downloaded once; camera frames and inference stay on the visitor's device. */

const state = {
  model: null,
  labels: null,
  translations: {},
  preprocessing: null,
  holistic: null,
  camera: null,
  frames: [],
  gapFrames: 0,
  busy: false,
  capturing: false,
  lastResultsAt: 0,
  overlayTick: 0,
};

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("./service-worker.js").catch(error => console.warn("Offline cache unavailable", error));
}

const $ = (id) => document.getElementById(id);
const status = (message, error = false) => {
  $("status").textContent = message;
  $("status").style.color = error ? "#b91c1c" : "";
};

function drawLandmarks(results) {
  const video = $("camera");
  const canvas = $("landmarks");
  if (!video || !canvas || !video.videoWidth || !video.videoHeight) return;
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const draw = (points, color, radius = 3, step = 1) => {
    if (!points?.length) return;
    ctx.fillStyle = color;
    for (let i = 0; i < points.length; i += step) {
      const point = points[i];
      ctx.beginPath();
      ctx.arc(point.x * canvas.width, point.y * canvas.height, radius, 0, Math.PI * 2);
      ctx.fill();
    }
  };
  draw(results.faceLandmarks, "rgba(59, 130, 246, .55)", 1.2, 8);
  draw(results.poseLandmarks, "#f59e0b", 3, 1);
  draw(results.leftHandLandmarks, "#22c55e", 4, 1);
  draw(results.rightHandLandmarks, "#ef4444", 4, 1);
}

function clamp(value, low, high) { return Math.max(low, Math.min(high, value)); }
function median(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function flattenLandmarks(landmarks, count, values, visibility = false) {
  const output = new Float32Array(count * values);
  if (!landmarks || !landmarks.length) return output;
  const limit = Math.min(count, landmarks.length);
  for (let i = 0; i < limit; i += 1) {
    const point = landmarks[i];
    const offset = i * values;
    output[offset] = point.x || 0;
    output[offset + 1] = point.y || 0;
    output[offset + 2] = point.z || 0;
    if (visibility) output[offset + 3] = point.visibility ?? 0;
  }
  return output;
}

function featureVector(results) {
  const vector = new Float32Array(1662);
  vector.set(flattenLandmarks(results.poseLandmarks, 33, 4, true), 0);
  vector.set(flattenLandmarks(results.faceLandmarks, 468, 3), 132);
  vector.set(flattenLandmarks(results.leftHandLandmarks, 21, 3), 1536);
  vector.set(flattenLandmarks(results.rightHandLandmarks, 21, 3), 1599);
  return vector;
}

function matchTrainingAspect(vector, width, height) {
  if (!width || !height) return vector;
  const factor = (16 / 9) / (width / height);
  if (Math.abs(factor - 1) < 0.001) return vector;
  const output = new Float32Array(vector);
  const groups = [[0, 33, 4], [132, 468, 3], [1536, 21, 3], [1599, 21, 3]];
  for (const [start, count, values] of groups) {
    let groupPresent = false;
    for (let i = 0; i < count * values; i += 1) {
      if (output[start + i] !== 0) { groupPresent = true; break; }
    }
    if (!groupPresent) continue;
    for (let i = 0; i < count; i += 1) {
      const index = start + i * values + 1;
      output[index] = 0.5 + (output[index] - 0.5) * factor;
    }
  }
  return output;
}

function hasActiveSigningHand(vector, hasRawHand) {
  if (!hasRawHand) return false;
  const leftShoulder = 11 * 4; const rightShoulder = 12 * 4;
  const lx = vector[leftShoulder]; const ly = vector[leftShoulder + 1];
  const rx = vector[rightShoulder]; const ry = vector[rightShoulder + 1];
  const lv = vector[leftShoulder + 3]; const rv = vector[rightShoulder + 3];
  if (lv <= 0.2 || rv <= 0.2) return true;
  const shoulderWidth = Math.abs(lx - rx);
  if (shoulderWidth < 0.05) return true;
  const waistY = ((ly + ry) / 2) + 1.5 * shoulderWidth;
  for (const start of [1536, 1599]) {
    if (vector[start] === 0 && vector[start + 1] === 0 && vector[start + 2] === 0) continue;
    const handY = (vector[start + 1] + vector[start + 9 * 3 + 1]) / 2;
    if (handY <= waistY) return true;
  }
  return false;
}

function resample(frames, targetLength) {
  if (frames.length === targetLength) return frames;
  const output = [];
  const maxIndex = frames.length - 1;
  for (let i = 0; i < targetLength; i += 1) {
    const position = (i * maxIndex) / (targetLength - 1);
    const left = Math.floor(position);
    const right = Math.min(maxIndex, left + 1);
    const weight = position - left;
    const row = new Float32Array(1662);
    for (let j = 0; j < row.length; j += 1) row[j] = frames[left][j] * (1 - weight) + frames[right][j] * weight;
    output.push(row);
  }
  return output;
}

function normalizedSequence(sequence) {
  const frames = sequence.length;
  const poseStart = 0;
  const faceStart = 132;
  const leftStart = 1536;
  const rightStart = 1599;
  const shoulderMidX = [], shoulderMidY = [], shoulderWidth = [], shoulderValid = [];
  const noseX = [], noseY = [], noseValid = [];

  for (let t = 0; t < frames; t += 1) {
    const row = sequence[t];
    const lx = row[poseStart + 11 * 4], ly = row[poseStart + 11 * 4 + 1];
    const rx = row[poseStart + 12 * 4], ry = row[poseStart + 12 * 4 + 1];
    const valid = Math.abs(lx) + Math.abs(ly) > 1e-4 && Math.abs(rx) + Math.abs(ry) > 1e-4 &&
      row[poseStart + 11 * 4 + 3] > 0.1 && row[poseStart + 12 * 4 + 3] > 0.1;
    shoulderValid.push(valid);
    shoulderMidX.push((lx + rx) / 2); shoulderMidY.push((ly + ry) / 2);
    shoulderWidth.push(Math.hypot(lx - rx, ly - ry));
    const nx = row[faceStart + 1 * 3], ny = row[faceStart + 1 * 3 + 1];
    noseX.push(nx); noseY.push(ny); noseValid.push(Math.abs(nx) + Math.abs(ny) > 1e-5);
  }

  const validShoulders = shoulderValid.map((ok, i) => ok ? i : -1).filter(i => i >= 0);
  const validNose = noseValid.map((ok, i) => ok ? i : -1).filter(i => i >= 0);
  let anchorX = 0.5, anchorY = 0.5, scale = 0.26;
  if (validShoulders.length) {
    anchorX = median(validShoulders.map(i => shoulderMidX[i]));
    anchorY = median(validShoulders.map(i => shoulderMidY[i]));
    scale = clamp(median(validShoulders.map(i => shoulderWidth[i])), 0.10, 1.20);
  } else if (validNose.length) {
    anchorX = median(validNose.map(i => noseX[i]));
    anchorY = median(validNose.map(i => noseY[i])) + 0.18;
  }

  const transformed = new Float32Array(frames * 1662);
  for (let t = 0; t < frames; t += 1) {
    const raw = sequence[t];
    const out = transformed.subarray(t * 1662, (t + 1) * 1662);
    for (let p = 0; p < 23; p += 1) {
      const ri = p * 4; const present = Math.abs(raw[ri]) + Math.abs(raw[ri + 1]) > 1e-5;
      if (present) {
        out[ri] = (raw[ri] - anchorX) / scale;
        out[ri + 1] = (raw[ri + 1] - anchorY) / scale;
        out[ri + 2] = raw[ri + 2] / scale;
        out[ri + 3] = clamp(raw[ri + 3], 0, 1);
      }
    }

    const fPresent = noseValid[t];
    const nose = faceStart + 1 * 3;
    const cheekX = raw[faceStart + 234 * 3] - raw[faceStart + 454 * 3];
    const cheekY = raw[faceStart + 234 * 3 + 1] - raw[faceStart + 454 * 3 + 1];
    const faceScale = clamp(Math.hypot(cheekX, cheekY), 0.04, 0.60);
    if (fPresent) {
      for (let p = 0; p < 468; p += 1) {
        const ri = faceStart + p * 3;
        out[ri] = ((raw[ri] - raw[nose]) / faceScale) * 0.18;
        out[ri + 1] = ((raw[ri + 1] - raw[nose + 1]) / faceScale) * 0.18;
        out[ri + 2] = ((raw[ri + 2] - raw[nose + 2]) / faceScale) * 0.18;
      }
      out[faceStart] = (raw[nose] - anchorX) / scale;
      out[faceStart + 1] = (raw[nose + 1] - anchorY) / scale;
    }

    for (const handStart of [leftStart, rightStart]) {
      let present = false;
      for (let j = 0; j < 63; j += 1) if (raw[handStart + j] !== 0) { present = true; break; }
      if (!present) continue;
      const wrist = handStart;
      out[handStart] = (raw[wrist] - anchorX) / scale;
      out[handStart + 1] = (raw[wrist + 1] - anchorY) / scale;
      out[handStart + 2] = raw[wrist + 2] / scale;
      const palm = Math.max(0.03, Math.min(0.50, Math.hypot(
        raw[handStart + 9 * 3] - raw[wrist], raw[handStart + 9 * 3 + 1] - raw[wrist + 1])));
      for (let p = 1; p < 21; p += 1) {
        const ri = handStart + p * 3;
        out[ri] = (raw[ri] - raw[wrist]) / palm;
        out[ri + 1] = (raw[ri + 1] - raw[wrist + 1]) / palm;
        out[ri + 2] = (raw[ri + 2] - raw[wrist + 2]) / palm;
      }
    }
  }

  const mean = state.preprocessing.normalization_params.mean;
  const std = state.preprocessing.normalization_params.std;
  for (let i = 0; i < transformed.length; i += 1) {
    transformed[i] = clamp(transformed[i], -10, 10);
    const feature = i % 1662;
    transformed[i] = (transformed[i] - mean[feature]) / (std[feature] < 1e-6 ? 1 : std[feature]);
  }
  return transformed;
}

async function classify(sequence) {
  const normalized = normalizedSequence(resample(sequence, 30));
  let input = tf.tensor(normalized, [1, 30, 1662], "float32");
  let output;
  let outputTensors = [];
  try {
    try {
      output = await state.model.executeAsync(input);
    } catch (gpuError) {
      // Some mobile WebGL implementations cannot execute TensorList/LSTM
      // graph nodes. Retry the same model on the portable TensorFlow.js CPU
      // backend before reporting a recognition failure.
      console.warn("WebGL inference failed; retrying on CPU", gpuError);
      const switched = await tf.setBackend("cpu");
      if (!switched) throw gpuError;
      await tf.ready();
      input.dispose();
      input = tf.tensor(normalized, [1, 30, 1662], "float32");
      output = await state.model.executeAsync(input);
    }
    outputTensors = Array.isArray(output)
      ? output.filter(tensor => tensor && typeof tensor.data === "function")
      : (output && typeof output.data === "function")
        ? [output]
        : Object.values(output || {}).filter(tensor => tensor && typeof tensor.data === "function");
    const tensor = outputTensors[0];
    if (!tensor) throw new Error("The browser model returned no prediction tensor.");
    const probabilities = Array.from(await tensor.data());
    const ranked = probabilities.map((value, index) => ({ value, index })).sort((a, b) => b.value - a.value);
    const best = ranked[0]; const second = ranked[1];
    const confidence = best.value; const margin = confidence - second.value;
    const id = state.labels.index_to_id[best.index];
    const malay = state.labels.index_to_label_ms[best.index] || id;
    const english = state.translations[id] || "";
    $("confidence").textContent = `${(confidence * 100).toFixed(1)}%`;
    if (confidence < 0.65 || margin < 0.08) {
      $("prediction").textContent = "Uncertain";
      $("translation").textContent = "Please repeat the sign with both hands and face visible";
      return;
    }
    $("prediction").textContent = english || malay;
    $("translation").textContent = english ? `${malay} · ${english}` : malay;
  } finally {
    outputTensors.forEach(tensor => tensor.dispose());
    input.dispose();
  }
}

async function recognizeSequence(sequence) {
  if (sequence.length < 6) {
    $("capture-status").textContent = "The sign was too short; try again.";
    return;
  }
  state.busy = true;
  state.capturing = false;
  state.frames = [];
  state.gapFrames = 0;
  $("capture-status").textContent = "Recognizing on this device…";
  try {
    await classify(sequence);
  } catch (error) {
    console.error(error);
    status("Browser inference failed. Reload the page and try again.", true);
  } finally {
    state.busy = false;
    $("capture-status").textContent = "Perform one sign, then lower both hands to finish.";
  }
}

async function onResults(results) {
  state.lastResultsAt = performance.now();
  state.overlayTick += 1;
  if (state.overlayTick % 2 === 0) drawLandmarks(results);
  if (state.busy) return;
  const facePresent = Boolean(results.faceLandmarks && results.faceLandmarks.length);
  const handsPresent = Boolean((results.leftHandLandmarks && results.leftHandLandmarks.length) ||
    (results.rightHandLandmarks && results.rightHandLandmarks.length));
  if (!state.capturing) {
    $("capture-status").textContent = handsPresent
      ? (facePresent ? "Face and hands tracked — perform one sign." : "Hands tracked — move your face into view too.")
      : (facePresent ? "Face tracked — show your hands to begin." : "Looking for your face and hands…");
  }
  const video = $("camera");
  const frame = matchTrainingAspect(featureVector(results), video.videoWidth, video.videoHeight);
  if (hasActiveSigningHand(frame, handsPresent)) {
    state.frames.push(frame);
    state.capturing = true; state.gapFrames = 0;
    $("capture-status").textContent = `Capturing sign (${state.frames.length} frames)… lower both hands to finish.`;
    // A complete webcam sign is normally 30 frames. Finalize at 30 as a
    // fallback when a browser keeps reporting a hand after it is lowered.
    if (state.frames.length >= 30) await recognizeSequence(state.frames.slice());
    return;
  }
  if (!state.capturing) return;
  state.gapFrames += 1;
  if (state.gapFrames < 8) return;
  await recognizeSequence(state.frames.slice());
}

async function startCamera() {
  if (!state.model) return;
  let stream = null;
  try {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("This browser does not support secure camera access. Open the link in Chrome or Safari.");
    }
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 360 } },
    });
    const video = $("camera");
    video.srcObject = stream;
    await new Promise(resolve => {
      if (video.readyState >= 1) resolve();
      else video.addEventListener("loadedmetadata", resolve, { once: true });
    });
    await video.play();
    const readyUntil = Date.now() + 5000;
    while ((!video.videoWidth || !video.videoHeight || video.readyState < 2) && Date.now() < readyUntil) {
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    if (!video.videoWidth || !video.videoHeight) throw new Error("The camera did not provide usable video frames.");
    state.holistic = new Holistic({ locateFile: file => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/${file}` });
    state.holistic.setOptions({ modelComplexity: 0, smoothLandmarks: true, enableSegmentation: false,
      smoothSegmentation: false, refineFaceLandmarks: false, minDetectionConfidence: 0.45, minTrackingConfidence: 0.35 });
    state.holistic.onResults(onResults);
    // Force initialization and verify that this browser can produce landmarks
    // before starting the continuous loop. This mirrors the laptop extractor's
    // first synchronous process() call and avoids silent WebAssembly startup failures.
    await state.holistic.send({ image: video });
    state.camera = { stream, stopped: false, frameBusy: false, frameHandle: null };
    const processFrame = async () => {
      if (!state.camera || state.camera.stopped) return;
      if (!state.camera.frameBusy) {
        state.camera.frameBusy = true;
        try { await state.holistic.send({ image: video }); }
        catch (error) {
          console.error(error);
          status("Browser landmark tracking failed. Reload in Chrome or Edge and try again.", true);
          stopCamera();
          return;
        }
        finally { state.camera.frameBusy = false; }
      }
      state.camera.frameHandle = requestAnimationFrame(processFrame);
    };
    processFrame();
    $("placeholder").hidden = true; $("start").disabled = true; $("stop").disabled = false;
    status("Camera active — inference stays on this device");
  } catch (error) {
    if (stream) stream.getTracks().forEach(track => track.stop());
    console.error(error);
    const message = error.name === "NotAllowedError"
      ? "Camera access was blocked. Open this link in Chrome or Safari and allow camera access."
      : (error.message || "Camera permission or browser support is required.");
    status(message, true);
  }
}

function stopCamera() {
  if (state.camera) {
    state.camera.stopped = true;
    if (state.camera.frameHandle) cancelAnimationFrame(state.camera.frameHandle);
    if (state.camera.stream) state.camera.stream.getTracks().forEach(track => track.stop());
  }
  $("camera").srcObject = null;
  state.camera = null; state.frames = []; state.capturing = false;
  $("placeholder").hidden = false; $("start").disabled = !state.model; $("stop").disabled = true;
  status(state.model ? "Model ready on this device" : "Loading the browser model…");
}

async function loadAssets() {
  try {
    const [labels, preprocessing, translations] = await Promise.all([
      fetch("./label_map.json").then(response => response.json()),
      fetch("./preprocessing.json").then(response => response.json()),
      fetch("./data/bim_translations.json").then(response => response.json()),
    ]);
    state.labels = labels; state.preprocessing = preprocessing; state.translations = translations;
    await tf.ready();
    state.model = await tf.loadGraphModel("./model/model.json");
    status(`Model ready — ${labels.num_classes} classes run locally on this device`);
    $("start").disabled = false;
  } catch (error) {
    console.error(error); status("Could not download the browser model. Check the connection and reload.", true);
  }
}

$("start").addEventListener("click", startCamera);
$("stop").addEventListener("click", stopCamera);
loadAssets();
