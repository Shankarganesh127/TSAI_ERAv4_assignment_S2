const uploadForm = document.getElementById('upload-form');
const imageInput = document.getElementById('image-input');
const controls = document.getElementById('controls');
const preview = document.getElementById('preview');
const originalImg = document.getElementById('original');
const resultImg = document.getElementById('result');
const kernelGrid = document.getElementById('kernel-grid');
const kernelSizeSel = document.getElementById('kernel-size');
const presetSel = document.getElementById('preset');
const normalizeCb = document.getElementById('normalize');
const grayscaleCb = document.getElementById('grayscale');
const applyBtn = document.getElementById('apply');

let imageId = null;
let kernelSize = 3;

function buildGrid(size) {
  kernelGrid.innerHTML = '';
  kernelGrid.style.gridTemplateColumns = `repeat(${size}, 80px)`;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const inp = document.createElement('input');
      inp.type = 'number';
      inp.step = '0.1';
      inp.value = (r === Math.floor(size/2) && c === Math.floor(size/2)) ? '1' : '0';
      kernelGrid.appendChild(inp);
    }
  }
}

function setPreset(name) {
  const size = parseInt(kernelSizeSel.value, 10);
  const vals = [];
  if (name === 'blur') {
    const v = 1; // normalize on server will scale
    for (let i = 0; i < size * size; i++) vals.push(v);
  } else if (name === 'sharpen' && size === 3) {
    vals.push(0,-1,0,-1,5,-1,0,-1,0);
  } else if (name === 'edge' && size === 3) {
    vals.push(-1,-1,-1,-1,8,-1,-1,-1,-1);
  } else if (name === 'emboss' && size === 3) {
    vals.push(-2,-1,0,-1,1,1,0,1,2);
  } else {
    // fallback identity
    for (let i = 0; i < size * size; i++) vals.push(0);
    vals[Math.floor(size*size/2)] = 1;
  }
  const inputs = kernelGrid.querySelectorAll('input');
  inputs.forEach((inp, i) => inp.value = vals[i] ?? 0);
}

function readKernel() {
  const inputs = kernelGrid.querySelectorAll('input');
  const size = parseInt(kernelSizeSel.value, 10);
  const arr = [];
  for (let r = 0; r < size; r++) {
    const row = [];
    for (let c = 0; c < size; c++) {
      row.push(parseFloat(inputs[r*size + c].value || '0'));
    }
    arr.push(row);
  }
  return arr;
}

uploadForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const fd = new FormData(uploadForm);
  const res = await fetch('/upload', { method: 'POST', body: fd });
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || 'Upload failed');
    return;
  }
  imageId = data.image_id;
  originalImg.src = data.original_url;
  resultImg.src = data.original_url;
  controls.classList.remove('hidden');
  preview.classList.remove('hidden');
});

kernelSizeSel.addEventListener('change', () => {
  kernelSize = parseInt(kernelSizeSel.value, 10);
  buildGrid(kernelSize);
  presetSel.value = 'custom';
});

presetSel.addEventListener('change', () => {
  if (presetSel.value !== 'custom') setPreset(presetSel.value);
});

applyBtn.addEventListener('click', async (e) => {
  e.preventDefault();
  if (!imageId) return;
  const body = {
    image_id: imageId,
    kernel: readKernel(),
    normalize: normalizeCb.checked,
    grayscale: grayscaleCb.checked,
  };
  const res = await fetch('/api/convolve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.error || 'Convolution failed');
    return;
  }
  resultImg.src = data.result_data_url;
});

// init
buildGrid(kernelSize);