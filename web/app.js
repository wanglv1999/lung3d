import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { parseCenterlines, buildCenterlineGeometry } from './tube.js?v=20261104a';
import { parseImplicit, buildImplicitGeometry } from './implicit.js?v=20261026a';

const params = new URLSearchParams(location.search);
const BASE = params.get('api') || location.origin;
const CASE_ID = params.get('case');

// 写接口凭据：管理链接 ?token=... 进页面后存到 sessionStorage 并从地址栏抹掉，
// 之后本标签页的上传自动带上 X-API-Token。普通扫码观看链接不需要任何凭据。
const WRITE_TOKEN = (() => {
  let t = params.get('token') || '';
  if (t) {
    try { sessionStorage.setItem('lung3d_write_token', t); } catch (e) {}
    params.delete('token');
    const q = params.toString();
    try {
      history.replaceState(null, '', location.pathname + (q ? '?' + q : '') + location.hash);
    } catch (e) {}
  } else {
    try { t = sessionStorage.getItem('lung3d_write_token') || ''; } catch (e) {}
  }
  return t;
})();

// 2026-11-24：?api= 能把所有请求指向任意地址。不加限制的话，管理员带着 token
// 打开一个 api=https://evil.example 的链接，下一次上传就会把写凭据送到对方服务器。
// 现在只对「同源」或「本机/内网调试地址」发凭据；确需跨源时用 ?allow_token=1 显式放行。
const _sameOrigin = (u) => {
  try { return new URL(u, location.href).origin === location.origin; } catch (e) { return false; }
};
const _localDebug = (u) => {
  try {
    const h = new URL(u, location.href).hostname;
    return h === 'localhost' || h === '127.0.0.1' || h === '::1' ||
           /^10\./.test(h) || /^192\.168\./.test(h) ||
           /^172\.(1[6-9]|2\d|3[01])\./.test(h);
  } catch (e) { return false; }
};
const TOKEN_ALLOWED = _sameOrigin(BASE) || _localDebug(BASE) ||
                      params.get('allow_token') === '1';
if (WRITE_TOKEN && !TOKEN_ALLOWED) {
  console.warn('[Lung3D] api 指向外部地址，已拒绝发送写凭据:', BASE);
}
const writeHeaders = () => (WRITE_TOKEN && TOKEN_ALLOWED
  ? { 'X-API-Token': WRITE_TOKEN } : {});

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1117);

const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 20000);
camera.position.set(120, 120, 180);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
document.getElementById('viewport').appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 1.1));
const dir = new THREE.DirectionalLight(0xffffff, 1.2);
dir.position.set(200, 300, 200);
scene.add(dir);
scene.add(new THREE.DirectionalLight(0xffffff, 0.4).translateX(-200).translateY(-150).translateZ(-150));

// 模型承载组：旋转 pivot 实现"相对视角固定"的旋转（与小程序的轨迹球一致）
const pivot = new THREE.Group();
scene.add(pivot);
const modelGroup = new THREE.Group();
pivot.add(modelGroup);
const camTarget = new THREE.Vector3(0, 0, 0);

const meshes = [];          // {key, group, visible}
let fitBox = null;
// 补充通道（环形 / 大而淡）补出来的淡磨玻璃（st.faint）是否显示。默认显示，医生可在侧栏关掉，
// 只看 DoG 主通道的结节——这类病灶很淡，不是每个医生都想在三维里看到。
let showFaint = true;
// 每次切病例递增；所有异步加载回调先比对版本，旧病例的结果直接丢弃，
// 不会把过期几何挂回场景（F12）。
let caseVersion = 0;

function disposeMaterial(mat) {
  if (!mat) return;
  // 材质上挂的贴图（map/normalMap/...）不会随 material.dispose() 一起释放
  for (const k of Object.keys(mat)) {
    const v = mat[k];
    if (v && v.isTexture) v.dispose();
  }
  mat.dispose();
}

function disposeObject(root) {
  if (!root) return;
  root.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) {
      if (Array.isArray(o.material)) o.material.forEach(disposeMaterial);
      else disposeMaterial(o.material);
    }
  });
}

// 只读运行统计：排障与回归测试用（不修改任何渲染状态）
window.lung3dStats = () => ({
  caseVersion,
  structures: meshes.length,
  memory: Object.assign({}, renderer.info.memory),
  programs: renderer.info.programs ? renderer.info.programs.length : 0,
  imCache: imCache.size,
  clCache: clCache.size,
});

const $ = (id) => document.getElementById(id);
const apiBase = BASE;

function showError(msg) {
  const e = $('error');
  e.hidden = false;
  e.textContent = msg;
}
function clearError() { $('error').hidden = true; }

// ---- 繁忙重试（2026-11-24）----
// nginx 对读请求限流：同一出口 IP 并发连接超限时，limit_conn / limit_req 会回 429
// （2026-11-24 之前是 503，看着像"数据坏了"）。医院内网 NAT 后十几台终端共用一个
// 公网 IP，后打开的人必然撞上限流；这里对 GET 做指数退避重试，让视图自己恢复，
// 不用医生手动刷新。404/401 这类确定性失败不重试，直接交给调用方判断。
const RETRY_STATUS = new Set([429, 502, 503, 504]);
const RETRY_TRIES = 3;
async function fetchRetry(url, tries = RETRY_TRIES) {
  let lastErr = null;
  for (let i = 0; i < tries; i++) {
    let r = null;
    try {
      r = await fetch(url);
    } catch (e) {
      lastErr = e;                       // 网络层失败（断网 / DNS / 连接被掐）也值得重试
    }
    if (r) {
      if (r.ok) return r;
      if (!RETRY_STATUS.has(r.status)) return r;
      lastErr = new Error('HTTP ' + r.status);
      // 服务端给了 Retry-After 就照它等（只认 1~5 秒，太长不如让用户自己刷新）
      const ra = parseInt(r.headers.get('Retry-After') || '0', 10);
      if (ra > 0 && ra <= 5) {
        await new Promise((res) => setTimeout(res, ra * 1000));
        continue;
      }
    }
    if (i < tries - 1) {
      // 300ms / 600ms 起步 + 抖动，避免同批请求同时醒来又撞一次
      await new Promise((res) => setTimeout(res, 300 * Math.pow(2, i) + Math.random() * 200));
    }
  }
  throw lastErr || new Error('请求失败');
}

// 限流耗尽的错误文案要和"真坏了"区分开，否则医生会以为数据丢了
function busyText(prefix, err) {
  const m = /HTTP (429|50[234])\b/.exec(String((err && err.message) || ''));
  if (m) {
    return prefix + '服务器繁忙（HTTP ' + m[1] + '，已自动重试 ' + RETRY_TRIES +
           ' 次），请稍后刷新页面';
  }
  return prefix + ((err && err.message) || '');
}

function fitCamera() {
  const savedPos = modelGroup.position.clone();
  const savedQ = pivot.quaternion.clone();
  modelGroup.position.set(0, 0, 0);
  pivot.quaternion.identity();
  pivot.updateMatrixWorld(true);
  const box = new THREE.Box3();
  modelGroup.traverse((o) => {
    if (o.isMesh && o.visible) {
      const b = new THREE.Box3().setFromObject(o);
      if (!b.isEmpty()) box.union(b);
    }
  });
  modelGroup.position.copy(savedPos);
  pivot.quaternion.copy(savedQ);
  if (box.isEmpty()) return;
  const size = new THREE.Vector3();
  box.getSize(size);
  const center = new THREE.Vector3();
  box.getCenter(center);
  // 模型中心移到原点，相机围绕原点旋转
  modelGroup.position.set(-center.x, -center.y, -center.z);
  camTarget.set(0, 0, 0);
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  // 按当前宽高比算"刚好放得下"的距离，再留 15% 边距。
  // 原来固定 1.9 倍：竖屏勉强合适，横向宽屏（手机上 3D 只占上半屏时 aspect<1）会显得偏小。
  const aspect = camera.aspect || 1;
  const halfFov = THREE.MathUtils.degToRad((camera.fov || 45) / 2);
  const dist = maxDim / (2 * Math.tan(halfFov) * Math.min(1, aspect)) * 1.15;
  camera.position.set(dist * 0.7, dist * 0.6, dist);
  camera.near = Math.max(0.1, maxDim / 10000);
  camera.far = maxDim * 50;
  camera.updateProjectionMatrix();
  camera.lookAt(camTarget);
}

function fitChanged() {
  if (meshes.length === 0) return;
  const box = new THREE.Box3();
  for (const m of meshes) {
    if (m.group.visible) {
      const b = new THREE.Box3().setFromObject(m.group);
      if (!b.isEmpty()) box.union(b);
    }
  }
  if (!box.isEmpty()) { fitBox = box; }
}

// 点击结构条依次循环这四档：0 → 20% → 50% → 100% → 0 …
const OPACITY_STEPS = [0, 0.2, 0.5, 1];
const FULL_LEVEL = OPACITY_STEPS.length - 1;

function applyLevel(entry) {
  const v = OPACITY_STEPS[entry.level];
  const opaque = v >= 1;
  // 0% 直接不渲染，省掉透明排序与绘制开销
  entry.visible = v > 0;
  // 淡磨玻璃被开关关掉时，几何与结构条一起收起（不是改成 0% 透明，
  // 那样结构条还占着一行，看不出是"被过滤"还是"被手动隐藏"）
  const faintOff = entry.faint && !showFaint;
  entry.group.visible = entry.visible && !faintOff;
  if (entry.chip) entry.chip.classList.toggle('faint-off', faintOff);
  for (const m of entry.mats) {
    // 100% 走不透明通道：不排序、不混色，边缘更实；其余档位必须开 transparent
    if (m.transparent === opaque) m.transparent = !opaque;
    m.opacity = v;
    // 半透明时关写深度，否则自身面片会互相遮挡出黑块。
    // 肺叶例外：五个肺叶相邻、叶间裂处两层曲面近共面，关掉深度写入会叠成
    // 一片"蛛网"纹；肺叶保持写深度，只让最近的一层参与混色。
    m.depthWrite = opaque || !!entry.isLobe;
    m.needsUpdate = true;
  }
  if (entry.chip) {
    const pct = Math.round(v * 100);
    entry.chip.dataset.op = String(pct);
    entry.chip.querySelector('.sop').textContent = pct + '%';
    entry.chip.title = '点击切换透明度：0% → 20% → 50% → 100%';
  }
}

function addStructure(st) {
  const version = caseVersion;
  const group = new THREE.Group();
  modelGroup.add(group);
  // 肺叶 / 肺段都是封闭的大曲面，一上来就 100% 会把血管全遮住，默认 20% 半透明。
  // 2026-10-26 起网页端不再输出肺叶，解剖分段改由肺段承担（role='segment'），
  // 但 lobe 分支保留，历史病例（Duan/Zhong/Dong 旧码）仍能正常打开。
  const shell = st.role === 'lobe' || st.role === 'segment';
  const startLevel = shell ? 1 : FULL_LEVEL;
  const entry = { key: st.key, group, mats: [], visible: true, level: startLevel,
                  chip: null, isLobe: shell,
                  // 补充通道补出的淡磨玻璃：侧栏「显示淡磨玻璃结节」开关控制
                  faint: !!(st.role === 'lesion' && st.faint) };
  meshes.push(entry);
  if (st.implicit) {
    addImplicitStructure(entry, st);
    renderStructRow(entry, st);
    return;
  }
  if (st.centerline) {
    addCenterlineStructure(entry, st);
    renderStructRow(entry, st);
    return;
  }
  const loader = new GLTFLoader();
  // 自己 fetch 再 parse：GLTFLoader.load 的 onError 只给一句字符串，拿不到状态码，
  // 没法判断"该重试"还是"真 404"。用 fetchRetry 拿到 Response 后再交给 loader.parse。
  fetchRetry(apiBase + st.mesh)
    .then((r) => {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.arrayBuffer();
    })
    .then((buf) => new Promise((res, rej) => loader.parse(buf, apiBase + '/', res, rej)))
    .then((gltf) => {
      if (version !== caseVersion) { disposeObject(gltf.scene); return; }
      gltf.scene.traverse((o) => {
        if (o.isMesh) {
          const isLobe = shell;
          ensureNormals(o);
          const mat = new THREE.MeshStandardMaterial({
            color: new THREE.Color(st.color[0], st.color[1], st.color[2]),
            // 哑光：粗糙表面在半透明+高光下会出现一片"蛛网"纹，
            // 把 roughness 提到 0.95、metalness 归零后就干净了
            roughness: isLobe ? 0.95 : 0.45,
            metalness: isLobe ? 0.0 : 0.05,
            transparent: true,
            opacity: 1,
            // 闭合大曲面且默认半透明：双面渲染会把背面也混进来，
            // 多个段互相叠加后满屏"纸屑"噪点，所以只画正面
            side: isLobe ? THREE.FrontSide : THREE.DoubleSide,
          });
          o.material = mat;
          o.castShadow = true;
          entry.mats.push(mat);
        }
      });
      group.add(gltf.scene);
      applyLevel(entry);      // 网格到位后把当前档位补上
      fitChanged();
      fitCamera();
    })
    .catch((err) => {
      if (version !== caseVersion) return;
      showError(busyText('加载网格失败：' + st.name + ' ', err));
    });
  renderStructRow(entry, st);
}

// ---- 中心线结构（血管/气管）：端上扫掠成圆台，不下载三角网格 ----
// 三个结构共用一个 centerlines.bin，按 URL 缓存，避免重复请求
const clCache = new Map();
function loadCenterlines(url) {
  if (!clCache.has(url)) {
    clCache.set(url, fetchRetry(apiBase + url)
      .then((r) => {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.arrayBuffer();
      })
      .then(parseCenterlines)
      .catch((err) => { clCache.delete(url); throw err; }));
  }
  return clCache.get(url);
}

function addCenterlineStructure(entry, st) {
  const version = caseVersion;
  const url = st.centerline_url || ('/api/centerlines/' + CASE_ID);
  loadCenterlines(url)
    .then((data) => {
      if (version !== caseVersion) return;   // 已切到别的病例，别把旧几何挂回来
      const pl = data[st.key];
      if (!pl) throw new Error('中心线里没有 ' + st.key);
      const geo = buildCenterlineGeometry(pl);
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(st.color[0], st.color[1], st.color[2]),
        roughness: 0.42,
        metalness: 0.05,
        transparent: true,
        opacity: 1,
        // 圆台是封闭曲面，背面只有在半透明档位才需要（能看出管腔层次）；
        // 不透明时 z-buffer 会吃掉背面，代价很小，所以统一双面省一套材质分支
        side: THREE.DoubleSide,
      });
      entry.mats.push(mat);
      entry.group.add(new THREE.Mesh(geo, mat));
      console.info('[centerline] ' + st.key + ' 顶点 ' + geo.userData.vertices +
                   ' 三角 ' + geo.userData.triangles);
      applyLevel(entry);
      fitChanged();
      fitCamera();
    })
    .catch((err) => {
      if (version !== caseVersion) return;
      showError(busyText('加载中心线失败：' + st.name + ' ', err));
    });
}

// ---- 隐式曲面结构（血管/气管）：服务端算好的 SDF 等值面 ----
// 与中心线共用"按 URL 缓存"，三个结构只下载一次。
// 数据量 1 MB 上下，比中心线（200 KB）大一个量级，但分叉处是 smooth-min
// 生成的圆角，没有过渡球与管壁相切的那圈折痕。
const imCache = new Map();
function loadImplicit(url) {
  if (!imCache.has(url)) {
    imCache.set(url, fetchRetry(apiBase + url)
      .then((r) => {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.arrayBuffer();
      })
      .then(parseImplicit)
      .catch((err) => { imCache.delete(url); throw err; }));
  }
  return imCache.get(url);
}

function addImplicitStructure(entry, st) {
  const version = caseVersion;
  const url = st.implicit_url || ('/api/implicit/' + CASE_ID);
  loadImplicit(url)
    .then((data) => {
      if (version !== caseVersion) return;
      const pl = data[st.key];
      if (!pl) throw new Error('隐式网格里没有 ' + st.key);
      const geo = buildImplicitGeometry(pl);
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(st.color[0], st.color[1], st.color[2]),
        roughness: 0.42,
        metalness: 0.05,
        transparent: true,
        opacity: 1,
        // 等值面是封闭曲面，半透明档位需要看到内壁层次，所以双面
        side: THREE.DoubleSide,
        // 量化 + 减面后的面法线本来就有细微抖动，flatShading 会放大成块感
        flatShading: false,
      });
      entry.mats.push(mat);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = 1;
      entry.group.add(mesh);
      console.info('[implicit] ' + st.key + ' 顶点 ' + geo.userData.vertices +
                   ' 三角 ' + geo.userData.triangles);
      applyLevel(entry);
      fitChanged();
      fitCamera();
    })
    .catch((err) => {
      if (version !== caseVersion) return;
      showError(busyText('加载血管曲面失败：' + st.name + ' ', err));
    });
}

// GLB 若没带 NORMAL（trimesh 5.0 默认不写法线），three.js 只能按三角形算法线，
// 每个小平面都会显形，曲面看起来就是"一堆三角形拼的锯齿"。
// GLB 是索引几何、顶点共享，这里补一次顶点法线即可平滑着色；
// 对已经上传的存量病例同样立即生效，不必重新出包。
function ensureNormals(o) {
  if (o.isMesh && o.geometry && !o.geometry.attributes.normal) {
    o.geometry.computeVertexNormals();
  }
}

function addCt(meshUrl) {
  const version = caseVersion;
  const group = new THREE.Group();
  modelGroup.add(group);
  const loader = new GLTFLoader();
  loader.load(apiBase + meshUrl, (gltf) => {
    if (version !== caseVersion) { disposeObject(gltf.scene); return; }
    gltf.scene.traverse((o) => {
      if (o.isMesh) {
        ensureNormals(o);
        o.material = new THREE.MeshStandardMaterial({
          color: new THREE.Color(0x8892a0),
          roughness: 0.8,
          metalness: 0.0,
          transparent: true,
          opacity: 0.18,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
      }
    });
    group.add(gltf.scene);
    const entry = { key: '__ct__', group, mats: [], visible: true };
    meshes.unshift(entry);
    fitChanged();
    fitCamera();
  }, undefined, () => {
    if (version === caseVersion) showError('加载 CT 轮廓失败');
  });
}

function renderStructRow(entry, st) {
  const item = document.createElement('button');
  item.type = 'button';
  item.className = 'struct';
  const sw = document.createElement('span');
  sw.className = 'swatch';
  sw.style.background = `rgb(${st.color[0]*255|0},${st.color[1]*255|0},${st.color[2]*255|0})`;
  const name = document.createElement('span');
  name.className = 'sname';
  // 肺段用字母短名（RS1 / LS1+2 …）：侧栏一行放得下，中文全名放到 title 里。
  // 18 段的中文名平均 7 个字，手机侧栏一行塞不下，只能截断成「右肺上叶…」。
  const segShort = (st.role === 'segment' && /^[LR]S[0-9+]+$/.test(st.key || ''))
    ? st.key : '';
  name.textContent = segShort || st.name;
  if (segShort && st.name && st.name !== segShort) item.title = st.name;
  const vol = document.createElement('span');
  vol.className = 'svol';
  // 小结构（3mm 级结节约 0.02 cm³）固定一位小数会显示成「0.0 cm³」，
  // 看着像算错了；1 cm³ 以下多给一位。
  const vv = st.volume_cm3 ?? 0;
  vol.textContent = (vv < 1 ? vv.toFixed(2) : vv.toFixed(1)) + ' cm³';
  const op = document.createElement('span');
  op.className = 'sop';
  item.append(sw, name, vol, op);
  if (entry.faint) {
    item.classList.add('faint');
    // 「淡」标记独立成 span：挂到 .sname 的 ::after 上会被 ellipsis 一起裁掉
    const tag = document.createElement('span');
    tag.className = 'sfaint';
    tag.textContent = '淡';
    item.insertBefore(tag, vol);
    item.title = (item.title ? item.title + ' ｜ ' : '') +
      '补充通道检出的淡磨玻璃（环形 / 大而淡），可用上方开关隐藏';
  }
  entry.chip = item;
  item.addEventListener('click', () => {
    entry.level = (entry.level + 1) % OPACITY_STEPS.length;
    applyLevel(entry);
  });
  applyLevel(entry);          // 先把 100% 的初始态刷到 chip 上
  $('struct-list').appendChild(item);
}

function renderCase(info) {
  // 先作废旧病例的所有在途请求，再释放 GPU 资源、清缓存（F12）
  caseVersion += 1;
  if (waitTimer) { clearTimeout(waitTimer); waitTimer = null; }
  clearError();
  disposeObject(modelGroup);
  while (modelGroup.children.length) modelGroup.remove(modelGroup.children[0]);
  imCache.clear();
  clCache.clear();
  meshes.length = 0;
  fitBox = null;
  $('struct-list').innerHTML = '';
  pivot.quaternion.identity();
  modelGroup.position.set(0, 0, 0);

  $('case-panel').hidden = false;
  $('case-name').textContent = info.name || info.case_id;
  const meta = [];
  if (info.dimensions) meta.push(info.dimensions.join('×'));
  if (info.spacing_mm) meta.push('体素 ' + info.spacing_mm.map(v => v.toFixed(1)).join('×') + ' mm');
  $('case-meta').textContent = meta.join(' ｜ ');

  if (info.ct_mesh) addCt(info.ct_mesh);
  // 开关的显隐：只要这一例有结节就显示，没有淡磨玻璃时置灰并说明原因。
  // 早先是「没有淡结节就整条隐藏」，医生会以为是页面缺功能（2026-12-04 反馈）。
  // 每个病例都从「显示」开始，免得上一个病例关掉后新病例一进来结节全不见。
  const lesions = (info.structures || []).filter((s) => s.role === 'lesion');
  const hasFaint = lesions.some((s) => s.faint);
  showFaint = true;
  $('faint-cb').checked = true;
  $('faint-cb').disabled = !hasFaint;
  $('faint-label').textContent = hasFaint ? '显示淡磨玻璃结节' : '本例未检出淡磨玻璃结节';
  $('faint-toggle').hidden = lesions.length === 0;
  $('faint-toggle').classList.toggle('is-off', !hasFaint);
  for (const st of info.structures) addStructure(st);
  if (info.structures.length === 0) showError('未提取到结构');
}

function uploadFiles(files) {
  if (!files || files.length === 0) return;
  if (waitTimer) { clearTimeout(waitTimer); waitTimer = null; }
  clearError();
  $('progress').hidden = false;
  const fd = new FormData();
  for (const f of files) fd.append('files', f);
  fetch(apiBase + '/api/process', { method: 'POST', body: fd, headers: writeHeaders() })
    .then(async (r) => {
      const data = await r.json().catch(() => null);
      if (!r.ok) {
        const msg = (data && (data.error || data.detail)) || ('HTTP ' + r.status);
        if (r.status === 401) {
          throw new Error('上传需要管理凭据，请使用带 token 的管理链接（' + msg + '）');
        }
        throw new Error(msg);
      }
      return data;
    })
    .then((info) => {
      if (info && info.status === 'processing') {
        waitCase(info.case_id, 0);
      } else {
        $('progress').hidden = true;
        renderCase(info);
      }
    })
    .catch((err) => {
      $('progress').hidden = true;
      // 上传接口限流更严（6 次/分），撞上时要说清是"忙"而不是"失败"
      showError(busyText('处理失败：', err));
    });
}

let waitTimer = null;
function waitCase(caseId, tries) {
  $('progress').textContent = '处理中…请稍候';
  fetch(apiBase + '/api/case/' + encodeURIComponent(caseId))
    .then(async (r) => {
      const data = await r.json().catch(() => null);
      if (r.status === 200 && data && data.structures) {
        $('progress').hidden = true;
        renderCase(data);
      } else if (r.status === 400 && data && data.error) {
        $('progress').hidden = true;
        showError(data.error);
      } else if (tries > 90) {
        $('progress').hidden = true;
        showError('处理超时，请稍后重试');
      } else {
        waitTimer = setTimeout(() => waitCase(caseId, tries + 1), 2000);
      }
    })
    .catch(() => {
      // 轮询阶段网络抖一下不要直接判死，继续等（超过 90 次仍然兜底报错）
      if (tries > 90) {
        $('progress').hidden = true;
        showError('网络错误，请稍后重新上传');
      } else {
        waitTimer = setTimeout(() => waitCase(caseId, tries + 1), 3000);
      }
    });
}

// ---------- 自定义鼠标控制：模型绕屏幕轴旋转（与小程序一致）----------
const SPEED = 0.005;
let drag = null;

function orbit(dx, dy) {
  const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
  const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
  const q = new THREE.Quaternion().setFromAxisAngle(up, dx * SPEED);
  q.multiply(new THREE.Quaternion().setFromAxisAngle(right, dy * SPEED));
  pivot.quaternion.premultiply(q);
}
function zoom(scale) {
  const d = new THREE.Vector3().subVectors(camTarget, camera.position).normalize();
  const dist = Math.max(camera.position.distanceTo(camTarget) * scale, 1);
  camera.position.copy(camTarget).addScaledVector(d, -dist);
  camera.lookAt(camTarget);
}
function pan(dx, dy) {
  const k = 0.002 * camera.position.distanceTo(camTarget);
  const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0).multiplyScalar(-dx * k);
  const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1).multiplyScalar(dy * k);
  const delta = right.add(up);
  camTarget.add(delta);
  camera.position.add(delta);
}

renderer.domElement.addEventListener('mousedown', (e) => {
  if (e.button === 0) drag = { mode: 'orbit', x: e.clientX, y: e.clientY };
  else if (e.button === 2) drag = { mode: 'pan', x: e.clientX, y: e.clientY };
});
window.addEventListener('mousemove', (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x;
  const dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.mode === 'orbit') orbit(dx, dy);
  else if (drag.mode === 'pan') pan(dx, dy);
});
window.addEventListener('mouseup', () => { drag = null; });
renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());
renderer.domElement.addEventListener('wheel', (e) => {
  e.preventDefault();
  zoom(e.deltaY > 0 ? 1.1 : 1 / 1.1);
}, { passive: false });
let touchState = null;

renderer.domElement.addEventListener('touchstart', (e) => {
  const ts = e.touches;
  if (ts.length >= 2) {
    touchState = {
      x1: ts[0].clientX, y1: ts[0].clientY,
      x2: ts[1].clientX, y2: ts[1].clientY,
      dist: Math.hypot(ts[0].clientX - ts[1].clientX, ts[0].clientY - ts[1].clientY),
    };
  } else if (ts.length === 1) {
    touchState = { x1: ts[0].clientX, y1: ts[0].clientY, dist: 0 };
  }
  e.preventDefault();
}, { passive: false });

renderer.domElement.addEventListener('touchmove', (e) => {
  if (!touchState) return;
  const ts = e.touches;
  if (ts.length >= 2) {
    const x2 = ts[1].clientX, y2 = ts[1].clientY;
    const d = Math.hypot(ts[0].clientX - x2, ts[0].clientY - y2);
    if (touchState.dist > 0) zoom(touchState.dist / Math.max(d, 1));
    const dx = ((ts[0].clientX - touchState.x1) + (x2 - touchState.x2)) / 2;
    const dy = ((ts[0].clientY - touchState.y1) + (y2 - touchState.y2)) / 2;
    pan(dx, dy);
    touchState.x1 = ts[0].clientX; touchState.y1 = ts[0].clientY;
    touchState.x2 = x2; touchState.y2 = y2; touchState.dist = d;
  } else if (ts.length === 1) {
    const dx = ts[0].clientX - touchState.x1;
    const dy = ts[0].clientY - touchState.y1;
    orbit(dx, dy);
    touchState.x1 = ts[0].clientX; touchState.y1 = ts[0].clientY;
  }
  e.preventDefault();
}, { passive: false });

renderer.domElement.addEventListener('touchend', () => { touchState = null; });

$('file-input').addEventListener('change', (e) => uploadFiles(e.target.files));
$('btn-upload-more').addEventListener('click', () => $('file-input').click());
$('upload-box').addEventListener('click', (e) => { if (e.target === $('upload-hint')) $('file-input').click(); });
$('btn-reset').addEventListener('click', fitCamera);
// 淡磨玻璃开关：只切换 group.visible 与结构条样式，不重新加载几何
$('faint-cb').addEventListener('change', (e) => {
  showFaint = !!e.target.checked;
  // CT 灰壳没有 level（不走透明度循环），别把 applyLevel 套到它身上
  meshes.forEach((m) => { if (m.key !== '__ct__') applyLevel(m); });
});
// CT 灰壳没有结构条，只做显示/隐藏，不参与透明度循环（它自身是 18% 的衬底）
$('btn-all').addEventListener('click', () => {
  meshes.forEach((m) => {
    if (m.key === '__ct__') { m.group.visible = true; return; }
    m.level = FULL_LEVEL; applyLevel(m);
  });
});
$('btn-none').addEventListener('click', () => {
  meshes.forEach((m) => {
    if (m.key === '__ct__') { m.group.visible = false; return; }
    m.level = 0; applyLevel(m);
  });
});

function resize() {
  const v = $('viewport');
  const w = v.clientWidth, h = v.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

(function animate() {
  requestAnimationFrame(animate);
  camera.lookAt(camTarget);
  renderer.render(scene, camera);
})();

if (CASE_ID) {
  // 扫码/深链进入的观看模式：手机端隐藏上传框与"生成小程序码"
  document.body.classList.add('view-mode');
  fetchRetry(apiBase + '/api/case/' + encodeURIComponent(CASE_ID))
    .then(r => r.json().then(info => ({ ok: r.ok, status: r.status, info })))
    .then(({ ok, status, info }) => {
      if (ok && info && info.structures) { renderCase(info); return; }
      // 404 = 病例被删除或已过期（后端 CASE_EXPIRE_DAYS 到期自动清理）
      if (status === 404) {
        showError('该病例不存在或已过期，请联系医生重新生成二维码');
        return;
      }
      if (info && info.error) { showError(info.error); return; }
      showError('未找到该数据');
    })
    .catch((err) => showError(busyText('加载数据失败：', err)));
}

// ---- 手机端结构条：溢出时给边缘淡出，提示"还能横向滑" ----
// 只加类，样式全在 style.css 的媒体查询里，桌面端不受影响。
(function chipFadeHint() {
  const list = $('struct-list');
  if (!list) return;
  const update = () => {
    const max = list.scrollWidth - list.clientWidth;   // 还能滑动的总距离
    if (max <= 2) {                                    // 没溢出：两边都不淡出
      list.classList.remove('fade-l', 'fade-r');
      return;
    }
    list.classList.toggle('fade-r', list.scrollLeft < max - 2);
    list.classList.toggle('fade-l', list.scrollLeft > 2);
  };
  list.addEventListener('scroll', update, { passive: true });
  window.addEventListener('resize', update);
  window.addEventListener('orientationchange', () => setTimeout(update, 120));
  // 结构项是分辨率加载完成后逐个插入的，宽度会变，用 MutationObserver 跟进
  new MutationObserver(update).observe(list, { childList: true });
  update();
})();
