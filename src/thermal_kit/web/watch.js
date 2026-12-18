(() => {
  'use strict';
  const $ = selector => document.querySelector(selector);
  const canvas = $('canvas');
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(canvas.width, canvas.height);
  const colors = new Uint8ClampedArray(256 * 4);
  // Inferno, Ironbow and White Hot, with the same stops as the dashboard.
  const palettes = [
    [[0,0,0,4],[14,28,16,68],[29,87,16,110],[43,138,34,106],[57,188,55,84],[71,228,90,49],[86,249,142,9],[100,252,255,164]],
    [[0,0,0,10],[18,32,0,128],[36,128,0,160],[54,210,40,80],[72,248,125,15],[88,255,215,60],[100,255,255,255]],
    [[0,0,0,0],[100,255,255,255]]
  ];
  let pixels;
  function draw() {
    if (!pixels) return;
    for (let i = 0; i < pixels.length; i++) {
      const c = pixels[i] * 4;
      image.data[i*4] = colors[c];
      image.data[i*4+1] = colors[c+1];
      image.data[i*4+2] = colors[c+2];
      image.data[i*4+3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }
  const buttons = document.querySelectorAll('button');
  function palette(index) {
    const stops = palettes[index];
    for (let i = 0, j = 1; i < 256; i++) {
      const x = i * 100 / 255;
      while (x > stops[j][0]) j++;
      const a = stops[j-1], b = stops[j];
      const f = (x - a[0]) / (b[0] - a[0]);
      for (let k = 1; k <= 3; k++) colors[i*4+k-1] = a[k] + f * (b[k] - a[k]);
    }
    $('#bar').style.background = `linear-gradient(90deg, ${stops.map(([p,r,g,b]) => `rgb(${r},${g},${b}) ${p}%`).join(',')})`;
    buttons.forEach((btn, n) => btn.setAttribute('aria-pressed', String(n === index)));
    draw();
  }
  buttons.forEach((btn, i) => btn.onclick = () => palette(i));
  palette(0);

  let socket, retry, lastFrame = 0, started, frames = [];
  function offline() {
    document.body.removeAttribute('data-live');
    $('#state').textContent = lastFrame ? '画面已中断' : '暂无信号';
    $('#message').textContent = '正在重试，请检查设备和网络';
    $('#rate').textContent = '— 帧/秒';
    $('#low').textContent = '低温';
    $('#high').textContent = '高温';
    pixels = null;
    frames = [];
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
  function paint({data}) {
    if (!(data instanceof ArrayBuffer) || data.byteLength !== 4 + canvas.width * canvas.height) return;
    const meta = new DataView(data);
    const temperature = offset => (meta.getUint16(offset, true) / 10 - 273.15).toFixed(1) + ' °C';
    pixels = new Uint8Array(data, 4);
    draw();
    if (!document.body.hasAttribute('data-live')) {
      document.body.setAttribute('data-live', '');
      $('#state').textContent = '实时';
    }
    $('#low').textContent = temperature(0);
    $('#high').textContent = temperature(2);
    lastFrame = Date.now();
    frames.push(lastFrame);
    while (frames[0] < lastFrame - 1000) frames.shift();
    $('#rate').textContent = `${frames.length} 帧/秒`;
    $('time').textContent = new Date(lastFrame).toTimeString().slice(0, 8);
  }
  function connect() {
    clearTimeout(retry);
    if (socket) {
      socket.onmessage = socket.onclose = null;
      socket.close();
    }
    started = Date.now();
    const wsUrl = new URL('ws/live', location.href).href.replace(/^http/, 'ws');
    socket = new WebSocket(wsUrl);
    socket.binaryType = 'arraybuffer';
    socket.onmessage = paint;
    socket.onclose = () => {
      offline();
      retry = setTimeout(connect, 1800);
    };
  }
  setInterval(() => {
    const idle = Date.now() - Math.max(started, lastFrame);
    if (idle >= 5000 && (pixels || $('#state').textContent === '连接中')) offline();
    if (idle >= 8000) connect();
  }, 250);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && Date.now() - lastFrame > 5000) {
      offline();
      connect();
    }
  });
  connect();
})();
