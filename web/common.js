// Phần dùng chung cho trang nhận dạng (app.js) và trang khảo sát dữ liệu (eda.js).
const labels = {
  cardboard: 'Bìa carton',
  'e-waste': 'Rác điện tử',
  glass: 'Thủy tinh',
  metal: 'Kim loại',
  organic: 'Rác hữu cơ',
  paper: 'Giấy',
  plastic: 'Nhựa',
  textile: 'Vải / dệt may',
  trash: 'Rác khác'
};

const number = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 1 });
const percent = value => `${number.format(value)}%`;
const byId = id => document.getElementById(id);

function el(tag, options = {}, ...children) {
  const { style, ...props } = options;
  const node = Object.assign(document.createElement(tag), props);
  if (style) Object.assign(node.style, style);
  node.append(...children);
  return node;
}
