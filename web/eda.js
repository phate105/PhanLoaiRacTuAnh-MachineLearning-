// Trang khảo sát dữ liệu (EDA).
// Mỗi dòng là một loại rác: tên, hình vẽ (nếu có), rồi các cột số.
function table(id, heads, rows, barHead) {
  const columns = [el('col', { className: 'col-name' }), ...(barHead ? [el('col')] : []),
    ...heads.map(() => el('col', { className: barHead ? 'col-num' : '' }))];
  const head = el('tr', {}, el('th', { scope: 'col' }, 'Loại rác'),
    ...(barHead ? [el('th', { scope: 'col', className: 'bar-head' }, barHead)] : []),
    ...heads.map(name => el('th', { scope: 'col' }, name)));
  const body = rows.map(row => el('tr', {}, el('th', { scope: 'row' }, labels[row.key]),
    ...(barHead ? [el('td', {}, row.plot)] : []),
    ...row.numbers.map(value => el('td', { className: 'num' }, value))));
  byId(id).replaceChildren(el('colgroup', {}, ...columns), el('thead', {}, head), el('tbody', {}, ...body));
}

function renderCounts(classes, { total, splits, broken }) {
  byId('count-lead').textContent = `${number.format(total)} ảnh, ${classes.length} loại rác, ${broken.length ? `${broken.length} ảnh hỏng` : 'không có ảnh hỏng'}. Chia thành train ${number.format(splits.train)}, val ${number.format(splits.val)} và test ${number.format(splits.test)} ảnh.`;
  table('count-chart', ['Train', 'Val', 'Test'], classes.map(item => ({
    key: item.key,
    plot: el('div', { className: 'bar-line' },
      el('div', { className: 'bar', style: { width: `${item.count / classes[0].count * 85}%` } }), number.format(item.count)),
    numbers: [item.train, item.val, item.test].map(value => number.format(value))
  })), 'Số ảnh');
}

function renderSamples(classes) {
  const select = byId('sample-choice');
  const show = () => {
    const item = classes.find(entry => entry.key === select.value);
    byId('samples').replaceChildren(...item.samples.map(sample =>
      el('img', { src: sample.src, alt: `${labels[item.key]}: ${sample.file}` })));
  };
  select.replaceChildren(...classes.map(item => el('option', { value: item.key }, labels[item.key])));
  select.addEventListener('change', show);
  show();
}

function renderSizes(classes) {
  table('size-table', ['Hay gặp nhất', 'Ảnh vuông', 'Ảnh ngang', 'Ảnh dọc'], classes.map(item => ({
    key: item.key,
    numbers: [`${item.top_size.width}×${item.top_size.height}`,
      ...['square', 'landscape', 'portrait'].map(shape => percent(item.shapes[shape]))]
  })));
}

// Màu tô chính là màu được đếm trong ảnh, nên đây là chỗ duy nhất trên trang có màu.
const colorGroups = [
  { key: 'red', name: 'Đỏ', fill: '#c4574e', text: '#fff' },
  { key: 'orange', name: 'Cam, vàng, nâu', fill: '#dd9a3c', text: '#1a1a1a' },
  { key: 'green', name: 'Xanh lá', fill: '#5f9150', text: '#fff' },
  { key: 'blue', name: 'Xanh dương, tím', fill: '#4f7fb8', text: '#fff' },
  { key: 'white', name: 'Trắng', fill: '#fff', text: '#1a1a1a' },
  { key: 'gray', name: 'Xám', fill: '#bdbdbd', text: '#1a1a1a' },
  { key: 'dark', name: 'Tối', fill: '#3a3a3a', text: '#fff' }
];

function renderColors(classes) {
  const legend = el('div', { className: 'legend' }, ...colorGroups.map(group =>
    el('span', {}, el('i', { style: { background: group.fill } }), group.name)));
  table('color-chart', [], classes.map(item => ({
    key: item.key,
    numbers: [],
    plot: el('div', { className: 'stack' }, ...colorGroups.map(group => {
      const share = item.colors[group.key];
      return el('span', {
        title: `${group.name}: ${percent(share)}`,
        style: { flexGrow: share, background: group.fill, color: group.text }
      }, share >= 10 ? `${Math.round(share)}%` : ''); // phần hẹp quá thì chỉ hiện số khi rê chuột
    }))
  })), legend);
}

function renderBrightness(counts) {
  const most = Math.max(...counts);
  byId('brightness-chart').replaceChildren(
    el('div', { className: 'columns-plot' }, ...counts.map(count => el('div', {},
      el('span', {}, number.format(count)),
      el('div', { style: { height: `${count / most * 100}%` } })))),
    el('div', { className: 'axis' }, ...[...counts, 0].map((_, step) => el('span', {}, String(step * 10)))));
}

function renderCopies({ by_class: byClass, verified_copies: verified, examples }) {
  const total = Object.values(byClass).reduce((sum, count) => sum + count, 0);
  if (!total) {
    byId('copy-section').hidden = true;
    return;
  }
  byId('copy-lead').textContent = `${number.format(total)} ảnh là bản xoay, lật hoặc đổi màu của ảnh khác. Ít nhất ${verified} ảnh test có bản sao nằm trong train.`;
  byId('copies').replaceChildren(...examples.map(pair => el('div', { className: 'pair' }, ...pair.map(image =>
    el('figure', {}, el('img', { src: image.src, alt: `${labels[image.label]}: ${image.file}` }),
      el('figcaption', {}, image.split))))));
}

async function load() {
  try {
    const response = await fetch('/eda/data.json', { cache: 'no-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    const classes = [...data.classes].sort((a, b) => b.count - a.count);
    renderCounts(classes, data);
    renderSamples(classes);
    renderSizes(classes);
    renderColors(classes);
    renderBrightness(data.brightness_histogram);
    renderCopies(data.augmented);
    byId('eda-message').hidden = true;
    byId('eda-content').hidden = false;
  } catch (error) {
    console.error(error);
    byId('eda-message').textContent = 'Chưa đọc được số liệu khảo sát. Hãy chạy eda.py rồi tải lại trang.';
    byId('eda-message').classList.add('error');
  }
}

load();
