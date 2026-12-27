// Trang nhận dạng ảnh.
const MAX_FILE_SIZE = 10 * 1024 * 1024;
const EMPTY = 'Chưa có ảnh.';

const viewer = byId('viewer');
const preview = byId('preview');
const video = byId('video');
const guide = byId('guide');
const imageInput = byId('image-input');
const message = byId('message');
const retry = byId('retry');

let model = { state: 'starting', message: 'Đang tải mô hình…' };
let current = null; // { file, name, label }: label chỉ có ở ảnh thử
const demoQueues = {}; // hàng đợi ảnh thử: "all" và từng loại
let demoTurn = 0;
let previewUrl = null;
let stream = null;
let frozen = false; // camera vẫn bật nhưng khung đang hiện ảnh vừa chụp
let request = null;

// Biểu đồ cột kiểu Excel. Chín cột luôn đứng yên một chỗ, chỉ độ cao thay đổi theo ảnh; cột của kết quả tô đen.
function renderScores(predictions = []) {
  const scores = new Map(predictions.map(item => [item.class, item.confidence]));
  const ticks = [0, 20, 40, 60, 80, 100];
  byId('scores').replaceChildren(
    el('div', { className: 'ticks' }, ...ticks.map(tick => el('span', { style: { bottom: `${tick}%` } }, `${tick}%`))),
    el('div', { className: 'plot' },
      ...ticks.slice(1).map(tick => el('i', { style: { bottom: `${tick}%` } })),
      ...Object.keys(labels).map(key => el('div', { className: key === predictions[0]?.class ? 'column best' : 'column' },
        el('span', {}, scores.has(key) ? percent(scores.get(key)) : ''),
        el('div', { style: { height: `${scores.get(key) || 0}%` } })))),
    el('span'), ...Object.values(labels).map(name => el('span', { className: 'name' }, name)));
}

function showMessage(text, { error = false, canRetry = false } = {}) {
  message.textContent = text;
  message.classList.toggle('error', error);
  byId('notice').hidden = false;
  retry.hidden = !canRetry;
  byId('result').hidden = true;
  renderScores();
}

function showResult(predictions, label) {
  const [best] = predictions;
  byId('notice').hidden = true;
  byId('best-name').textContent = labels[best.class];
  byId('best-score').textContent = percent(best.confidence);
  document.querySelectorAll('.truth').forEach(cell => { cell.hidden = !label; });
  byId('truth').textContent = label ? labels[label] : '';
  byId('verdict').textContent = label === best.class ? 'Đoán đúng' : 'Đoán sai';
  byId('result').hidden = false;
  renderScores(predictions);
}

// Hiện đúng một trong ba thứ trong khung: lời nhắc, ảnh đã chọn hoặc camera.
function updateViewer() {
  const live = !!stream && !frozen;
  video.hidden = !live;
  guide.hidden = !live;
  preview.hidden = live || !current;
  byId('viewer-hint').hidden = live || !!current;
  byId('capture').textContent = frozen ? 'Chụp lại' : 'Chụp';
  byId('camera-actions').hidden = !stream;
  byId('pick-actions').hidden = !!stream;
}

async function classify() {
  if (!current) return;
  if (model.state !== 'ready') {
    showMessage(model.message, { error: model.state === 'error' });
    return;
  }
  const image = current;
  request?.abort();
  const controller = new AbortController();
  request = controller;
  // Thường chỉ mất vài chục ms: giữ kết quả cũ trong lúc chờ để trang không nhấp nháy.
  const waiting = window.setTimeout(() => showMessage('Đang nhận dạng…'), 250);
  try {
    const body = new FormData();
    body.append('image', image.file, image.name);
    const response = await fetch('/api/predict', { method: 'POST', body, signal: controller.signal });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Không nhận dạng được ảnh này.');
    if (!data.predictions?.length) throw new Error('Mô hình không trả về kết quả. Hãy thử ảnh khác.');
    if (request === controller) showResult(data.predictions, image.label);
  } catch (error) {
    if (request !== controller) return;
    const text = error instanceof TypeError ? 'Không kết nối được máy chủ.' : error.message;
    showMessage(text, { error: true, canRetry: true });
  } finally {
    window.clearTimeout(waiting);
  }
}

function useImage(file, name = file?.name, label = null) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showMessage(`${name} không phải là ảnh.`, { error: true });
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    showMessage(`${name} lớn hơn 10 MB. Hãy chọn ảnh nhỏ hơn.`, { error: true });
    return;
  }
  current = { file, name, label };
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  frozen = !!stream;
  updateViewer();
  classify();
}

async function loadDemoImages() {
  try {
    const { demo_images: images } = await (await fetch('/eda/data.json')).json();
    demoQueues.all = images.sort(() => Math.random() - 0.5);
    for (const image of images) (demoQueues[image.label] ??= []).push(image);
    byId('demo-class').replaceChildren(
      el('option', { value: 'all' }, 'Ngẫu nhiên'),
      ...Object.keys(labels).filter(key => demoQueues[key]).map(key => el('option', { value: key }, labels[key])));
    byId('demo-box').hidden = !images.length;
  } catch {
    // Chưa chạy eda.py thì không có ảnh thử: nút vẫn ẩn.
  }
}

// Mỗi lần bấm lấy ảnh kế tiếp của loại đang chọn; hết lượt thì quay vòng.
async function nextDemoImage() {
  const queue = demoQueues[byId('demo-class').value];
  const image = queue.shift();
  queue.push(image);
  const turn = ++demoTurn; // bấm nhanh thì chỉ hiện ảnh của lần bấm cuối
  try {
    const response = await fetch(image.src);
    if (!response.ok) throw new Error();
    const file = await response.blob();
    if (turn === demoTurn) useImage(file, image.file, image.label);
  } catch {
    if (turn === demoTurn) showMessage('Không tải được ảnh thử.', { error: true });
  }
}

async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage('Trình duyệt chỉ cho dùng camera khi mở trang bằng localhost hoặc HTTPS.', { error: true });
    return;
  }
  byId('open-camera').disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false
    });
    video.srcObject = stream;
    waitForCapture();
  } catch (error) {
    showMessage(error.name === 'NotAllowedError'
      ? 'Trình duyệt đang chặn camera. Hãy cho phép rồi thử lại.'
      : 'Không bật được camera. Hãy kiểm tra thiết bị.', { error: true });
  } finally {
    byId('open-camera').disabled = false;
    updateViewer();
  }
}

function waitForCapture() {
  request?.abort();
  request = null;
  showMessage('Đưa món rác lại gần cho gần đầy ô vuông rồi bấm Chụp. Nền phía sau càng trơn càng dễ đoán đúng.');
}

function closeCamera() {
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  frozen = false;
  video.srcObject = null;
  byId('capture').disabled = true;
  updateViewer();
}

// Bỏ ảnh vừa chụp và quay lại khung camera.
function retake() {
  current = null;
  frozen = false;
  waitForCapture();
  updateViewer();
  video.play().catch(() => {});
}

// Chỉ lấy phần trong khung ngắm: mô hình nhìn cả ảnh nên tay và căn phòng phía sau dễ làm nó đoán sai.
function capture() {
  if (!video.videoWidth) return;
  const { videoWidth: width, videoHeight: height } = video;
  // Video phủ kín khung (object-fit: cover) và khung ngắm nằm chính giữa.
  const scale = Math.max(video.clientWidth / width, video.clientHeight / height);
  const side = Math.round(guide.clientWidth / scale);
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = side;
  canvas.getContext('2d').drawImage(video, (width - side) / 2, (height - side) / 2, side, side, 0, 0, side, side);
  canvas.toBlob(blob => {
    if (blob) useImage(blob, 'camera.jpg');
    else showMessage('Không chụp được ảnh. Hãy thử lại.', { error: true });
  }, 'image/jpeg', 0.9);
}

async function pollModel() {
  const before = model.state;
  try {
    const status = await (await fetch('/api/status')).json();
    model = { state: status.state, message: status.message };
  } catch {
    model = { state: 'error', message: 'Không kết nối được máy chủ. Hãy chạy webapp.py rồi tải lại trang.' };
  }
  if (model.state === 'ready') {
    if (current && before !== 'ready') classify();
    else if (!current && !stream) showMessage(EMPTY);
    return;
  }
  showMessage(model.message, { error: model.state === 'error' });
  if (model.state !== 'error') window.setTimeout(pollModel, 2000);
}

byId('choose').addEventListener('click', () => imageInput.click());
byId('demo').addEventListener('click', nextDemoImage);
byId('demo-class').addEventListener('change', nextDemoImage);
imageInput.addEventListener('change', () => {
  useImage(imageInput.files[0]);
  imageInput.value = '';
});
retry.addEventListener('click', classify);
byId('open-camera').addEventListener('click', openCamera);
byId('capture').addEventListener('click', () => (frozen ? retake() : capture()));
byId('close-camera').addEventListener('click', () => {
  const hasResult = frozen;
  closeCamera();
  if (hasResult) return; // ảnh vừa chụp và kết quả của nó vẫn giữ trên trang
  if (current) classify();
  else showMessage(EMPTY);
});
video.addEventListener('loadedmetadata', () => { byId('capture').disabled = false; });

viewer.addEventListener('dragover', event => {
  event.preventDefault();
  viewer.classList.add('dragging');
});
viewer.addEventListener('dragleave', () => viewer.classList.remove('dragging'));
viewer.addEventListener('drop', event => {
  event.preventDefault();
  viewer.classList.remove('dragging');
  useImage(event.dataTransfer.files[0]);
});

// Ảnh nhỏ chỉ phóng tối đa 1,5 lần để không bị mờ.
preview.addEventListener('load', () => {
  preview.style.maxWidth = `${preview.naturalWidth * 1.5}px`;
  preview.style.maxHeight = `${preview.naturalHeight * 1.5}px`;
});

window.addEventListener('pagehide', closeCamera);
showMessage(model.message);
updateViewer();
loadDemoImages();
pollModel();
