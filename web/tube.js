// 中心线扫掠成圆柱/圆台（方案A 的端上实现）
//
// 后端只传「骨架折线 + 每点半径」（约 200 KB），前端扫掠出真正的管状曲面。
// 相比传等值面三角网格（8~9 MB）：数据量降 40 倍，且管径是解析圆——
// 任意放大都不会看到多边形棱。
//
// 四个关键点：
//   1) 折线不能直接扫掠。骨架点间距 2~3 mm、管半径 1~2 mm，直接扫出来是
//      「一节节短棒 + 折角」，像一串香肠。这里先用 Catmull-Rom 样条把折线
//      细分成光滑曲线，曲率大的地方细分得密、直的地方几乎不细分。
//   2) 光在分支内部平滑还不够。分叉处父管末端的切向和子管首端的切向不同，
//      接起来是硬折角。做法是把相邻分支的点借过来当外推控制点——这样父管
//      和子管在分叉点共享切线，成为一条连续的曲线。
//   3) 每环的正交基用「平行传输」(parallel transport) 逐个旋转，不能每点各自
//      取任意垂直向量，否则管子在拐弯处会扭转、出现螺旋状褶皱。
//   4) 三条以上分支汇聚处放一个填缝球，把两根管子表面相交的折痕包成圆角。
//      球半径必须略大于管半径（1.08 倍）：等于管半径时球面与管壁相切、被
//      完全包在管腔里，什么也填不上；太大又会变成一颗可见的瘤子。
//   5) 分叉端头用浅穹顶而不是平圆盘：平盘正对「裆部」，朝后的月牙会裸露在
//      管腔外，放大看是一道平口白边。

import * as THREE from 'three';

const MAGIC = 'L3DCL01\n';
// 节点聚合的量化步长：1/1000 mm。同一骨架节点在各分支里的坐标完全相同，能精确并上
const QK = 1000;

/** 解析后端 centerlines.bin（见 lung3d_vessels.write_centerlines_bin）。 */
export function parseCenterlines(buffer) {
  const dv = new DataView(buffer);
  let magic = '';
  for (let i = 0; i < 8; i++) magic += String.fromCharCode(dv.getUint8(i));
  if (magic !== MAGIC) throw new Error('中心线格式不匹配');

  let o = 8;
  const n = dv.getUint32(o, true); o += 4;
  const dec = new TextDecoder('utf-8');
  const out = {};
  for (let s = 0; s < n; s++) {
    const kl = dv.getUint8(o); o += 1;
    const key = dec.decode(new Uint8Array(buffer, o, kl)); o += kl;
    const npts = dv.getUint32(o, true); o += 4;
    const nb = dv.getUint32(o, true); o += 4;
    // 头部是变长的（key 长度不固定），offset 不一定 4 字节对齐，
    // 直接 new Float32Array(buffer, o, n) 会抛 RangeError，必须先 slice 出来。
    const pos = new Float32Array(buffer.slice(o, o + npts * 12)); o += npts * 12;
    const rad = new Float32Array(buffer.slice(o, o + npts * 4)); o += npts * 4;
    const offs = new Uint32Array(buffer.slice(o, o + (nb + 1) * 4)); o += (nb + 1) * 4;
    out[key] = { pos, rad, offs, npts, nbranch: nb };
  }
  return out;
}

// 截面边数：按**本条分支最粗处**分档。
// 试过整棵树统一边数（想消掉「父子管多边形阶数突变」），实测得不偿失：
// 主干半径 15.6mm 统一到 16 边后，管壁在放大时是肉眼可见的大平面，
// 而分支阶数突变本来就被分叉处的填缝球盖住了。所以还是按分支粗细分档。
function segFor(r) {
  if (r < 1.4) return 10;
  if (r < 2.6) return 12;
  if (r < 4.5) return 16;
  if (r < 7.0) return 20;
  return 24;
}

// 分叉处过渡球的经纬段数：跟着半径走，细分叉 14×7、主干分叉 32×16。
// 原来一律 6×4，一个十来个像素的疙瘩，比不填还难看。
function ballFor(r) {
  const lon = Math.min(32, Math.max(14, Math.round(2.2 * r)));
  return [lon, Math.max(7, Math.round(lon / 2))];
}

// 取与 t 垂直的任一单位向量（选与 t 最不平行的坐标轴叉乘，数值最稳）
function perpTo(tx, ty, tz) {
  const ax = Math.abs(tx), ay = Math.abs(ty), az = Math.abs(tz);
  let px = 0, py = 0, pz = 0;
  if (ax <= ay && ax <= az) px = 1;
  else if (ay <= az) py = 1;
  else pz = 1;
  let nx = ty * pz - tz * py;
  let ny = tz * px - tx * pz;
  let nz = tx * py - ty * px;
  const L = Math.hypot(nx, ny, nz) || 1;
  return [nx / L, ny / L, nz / L];
}

// 把 v 绕「from -> to」的最小旋转一起转（Rodrigues，c = from × to）
function rotWith(v, fx, fy, fz, tx, ty, tz) {
  const cx = fy * tz - fz * ty;
  const cy = fz * tx - fx * tz;
  const cz = fx * ty - fy * tx;
  const d = fx * tx + fy * ty + fz * tz;
  const k = 1 / (1 + d + 1e-12);
  const vx = v[0], vy = v[1], vz = v[2];
  const wx = cy * vz - cz * vy;
  const wy = cz * vx - cx * vz;
  const wz = cx * vy - cy * vx;
  const w2x = cy * wz - cz * wy;
  const w2y = cz * wx - cx * wz;
  const w2z = cx * wy - cy * wx;
  v[0] = vx + wx + w2x * k;
  v[1] = vy + wy + w2y * k;
  v[2] = vz + wz + w2z * k;
  return v;
}

// 一维 Catmull-Rom（半径用）
function cat1(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return 0.5 * ((2 * p1) + (-p0 + p2) * t +
                (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
                (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}

// 曲率越大的段细分越密：直线段 2.5 mm 一个环，转 15° 以上降到 0.5 mm
function stepFor(turn) {
  return 2.5 - 2.0 * Math.min(1, turn / 0.26);
}

// 端盖的纬度段数。1 = 平圆盘。
//   * 末梢（度 1）：3 段，收成半球盲端，解剖上血管/支气管末端就是钝圆的；
//   * 分叉处端头：平圆盘。试过浅穹顶（2 段），在粗管上会从相邻管壁「顶穿」
//     出去——半径 10mm 的穹顶高 3mm，直接戳到旁边的管子外面，形成一个
//     带锯齿边的盖子。平圆盘至少完全落在管腔里。
const CAP_LAT_TIP = 3;
const CAP_LAT_JOINT = 1;

// ---------- 末梢半径收缩 ----------
// 后端 lung3d_vessels._tip_shrink 的等价实现，参数保持一致。
// 关键：末点坐标一个都不动，只把末段 Lc 内的环半径按 (1-x)^gamma 收细。
// 所以整棵树的长度、包围盒、分支数全不变，只是末端自然变尖。
// 做在环半径上（比骨架点密 2~14 倍），过渡比后端做法更光顺。
const TIP_SHRINK_K = 3.5;    // 收缩段长度 = k × 末端半径
const TIP_END_MM = 0.25;     // 末端收到的绝对半径（mm）
const TIP_MAX_MM = 5.0;      // 收缩段长度上限
const TIP_GAMMA = 1.0;       // 1 = 恒定锥角的圆锥，最接近解剖形态

/**
 * 从分支某一端往回收细半径。fromEnd=true 收末端，false 收首端。
 * 只处理叶子端，且收缩长度不超过分支自身长度（不跨分叉点）——
 * 一旦跨过分叉点，父管径会被一起收细，管身上出现「糖葫芦」。
 */
function taperTip(P, R, cnt, fromEnd) {
  if (cnt < 2) return;
  const it = fromEnd ? -1 : 1;
  const i0 = fromEnd ? cnt - 1 : 0;
  const r0 = R[i0];
  if (!(r0 > 1e-6)) return;

  let total = 0;
  for (let i = 1; i < cnt; i++) {
    const a = i * 3, b = a - 3;
    total += Math.hypot(P[a] - P[b], P[a + 1] - P[b + 1], P[a + 2] - P[b + 2]);
  }
  let Lc = TIP_SHRINK_K * r0;
  if (TIP_MAX_MM) Lc = Math.min(Lc, TIP_MAX_MM);
  Lc = Math.min(Lc, total);
  if (Lc <= 1e-3) return;

  // 细管的 ratio 被 0.05 兜住（保留一点圆头，不至于连尖都收没了）；
  // 粗管最多收到 0.85 倍，否则一根粗主干会被掐成针。
  const ratio = Math.max(0.05, Math.min(0.85, TIP_END_MM / r0));
  let d = 0, i = i0;
  for (let step = 0; step < cnt; step++) {
    if (step > 0) {
      const a = i * 3, b = (i - it) * 3;
      d += Math.hypot(P[a] - P[b], P[a + 1] - P[b + 1], P[a + 2] - P[b + 2]);
    }
    const x = Math.min(1, d / Lc);
    const mult = 1 - (1 - ratio) * Math.pow(1 - x, TIP_GAMMA);
    R[i] = Math.max(R[i] * mult, 0.12);
    if (x >= 1) break;
    i += it;
  }
}

function capVerts(m, lat) {
  return lat <= 1 ? 1 : (lat - 1) * m + 1;
}

// 端盖三角数：环带 (lat-1) 段各 2m 个，加极点扇面 m 个。
// 之前这里少算了 2m 个，索引缓冲写满后静默丢弃尾部——最后几个端盖会破洞。
function capTris(m, lat) {
  return lat <= 1 ? m : 2 * m * (lat - 1) + m;
}

// 一个端盖。(ax,ay,az) 是端盖朝向（背离管腔），(nx,..) (bx,..) 是该端环的正交基。
// 顶点法线取径向——半球和平盘都适用，且与侧面同一个光照模型。
function buildCap(P, NR, IDX, vp, ip, cx, cy, cz, r, m,
                  ax, ay, az, nx, ny, nz, bx, by, bz, ringBase, lat) {
  if (lat <= 1) {
    const c = vp++;
    P[c * 3] = cx; P[c * 3 + 1] = cy; P[c * 3 + 2] = cz;
    NR[c * 3] = ax; NR[c * 3 + 1] = ay; NR[c * 3 + 2] = az;
    for (let j = 0; j < m; j++) {
      IDX[ip++] = c; IDX[ip++] = ringBase + ((j + 1) % m); IDX[ip++] = ringBase + j;
    }
    return [vp, ip];
  }
  let prev = ringBase;
  for (let a = 1; a < lat; a++) {
    const phi = (Math.PI / 2) * (1 - a / lat);
    const cp2 = Math.cos(phi), sp2 = Math.sin(phi);
    const ring = vp;
    for (let j = 0; j < m; j++) {
      const th = (2 * Math.PI * j) / m;
      const cs = Math.cos(th), sn = Math.sin(th);
      const ux = cp2 * ax + sp2 * (cs * nx + sn * bx);
      const uy = cp2 * ay + sp2 * (cs * ny + sn * by);
      const uz = cp2 * az + sp2 * (cs * nz + sn * bz);
      NR[vp * 3] = ux; NR[vp * 3 + 1] = uy; NR[vp * 3 + 2] = uz;
      P[vp * 3] = cx + r * ux; P[vp * 3 + 1] = cy + r * uy; P[vp * 3 + 2] = cz + r * uz;
      vp++;
    }
    for (let j = 0; j < m; j++) {
      const j2 = (j + 1) % m;
      IDX[ip++] = prev + j;  IDX[ip++] = prev + j2; IDX[ip++] = ring + j2;
      IDX[ip++] = prev + j;  IDX[ip++] = ring + j2; IDX[ip++] = ring + j;
    }
    prev = ring;
  }
  const pole = vp++;
  NR[pole * 3] = ax; NR[pole * 3 + 1] = ay; NR[pole * 3 + 2] = az;
  P[pole * 3] = cx + r * ax; P[pole * 3 + 1] = cy + r * ay; P[pole * 3 + 2] = cz + r * az;
  for (let j = 0; j < m; j++) {
    IDX[ip++] = prev + j; IDX[ip++] = prev + ((j + 1) % m); IDX[ip++] = pole;
  }
  return [vp, ip];
}

/**
 * 把一条结构的中心线扫掠成一个 BufferGeometry。
 * payload = parseCenterlines(buf)[key]
 */
export function buildCenterlineGeometry(payload) {
  const { pos, rad, offs } = payload;
  const nbr = offs.length - 1;
  if (!nbr) throw new Error('中心线为空');

  // ---------- 1. 节点表：同一条骨架节点上挂着哪些分支端点 ----------
  const nodeKey = (i) =>
    (Math.round(pos[i * 3] * QK)) + ',' +
    (Math.round(pos[i * 3 + 1] * QK)) + ',' +
    (Math.round(pos[i * 3 + 2] * QK));

  const nodes = new Map();   // key -> [{b, end, dx, dy, dz, r}]
  for (let b = 0; b < nbr; b++) {
    const o0 = offs[b], o1 = offs[b + 1];
    const n = o1 - o0;
    if (n < 2) continue;
    for (let e = 0; e < 2; e++) {
      // 端点与「从该端点朝分支内部第一点」——用来定离开节点的方向
      const iEnd = e ? o1 - 1 : o0;
      const iIn = e ? o1 - 2 : o0 + 1;
      let dx = pos[iIn * 3] - pos[iEnd * 3];
      let dy = pos[iIn * 3 + 1] - pos[iEnd * 3 + 1];
      let dz = pos[iIn * 3 + 2] - pos[iEnd * 3 + 2];
      const L = Math.hypot(dx, dy, dz) || 1;
      const k = nodeKey(iEnd);
      let arr = nodes.get(k);
      if (!arr) { arr = []; nodes.set(k, arr); }
      arr.push({ b, end: e, dx: dx / L, dy: dy / L, dz: dz / L,
                 r: rad[iEnd], iEnd, iIn });
    }
  }

  // ---------- 2. 逐分支细分（跨分支切线连续） ----------
  // 根部识别：最粗的那个自由端。它不是「渐细的末梢」，而是被纵隔/心脏截断的
  // 主干（肺动脉根部半径十几毫米），给它半球帽就变成一个巨大的指尖，
  // 主干看上去像一根手指。用平口如实交代「这里被切断了」。
  let rootKey = null, rootR = 0;
  for (const [k, arr] of nodes) {
    if (arr.length !== 1) continue;
    if (arr[0].r > rootR) { rootR = arr[0].r; rootKey = k; }
  }

  const plan = [];
  let nv = 0, ni = 0;
  for (let b = 0; b < nbr; b++) {
    const o0 = offs[b], o1 = offs[b + 1];
    const n = o1 - o0;
    if (n < 2) continue;

    // 两个外推控制点：在节点上找「方向最接近反向」的那条分支，借它的内侧点。
    // 找不到（末梢）就镜像自己的第一段，保证端点切线不至于突兀。
    const ext = [];
    for (let e = 0; e < 2; e++) {
      const iEnd = e ? o1 - 1 : o0;
      const peers = nodes.get(nodeKey(iEnd)) || [];
      let best = null, bestDot = 1e9;
      for (let q = 0; q < peers.length; q++) {
        const p = peers[q];
        if (p.b === b && p.end === e) continue;         // 排除自己这一端
        const self = peers.find((z) => z.b === b && z.end === e);
        if (!self) continue;
        const dot = p.dx * self.dx + p.dy * self.dy + p.dz * self.dz;
        if (dot < bestDot) { bestDot = dot; best = p; }
      }
      if (best) {
        ext.push([pos[best.iIn * 3], pos[best.iIn * 3 + 1],
                  pos[best.iIn * 3 + 2], rad[best.iIn]]);
      } else {
        // 镜像：端点往外延一段等于首段长度
        const iIn = e ? o1 - 2 : o0 + 1;
        ext.push([2 * pos[iEnd * 3] - pos[iIn * 3],
                  2 * pos[iEnd * 3 + 1] - pos[iIn * 3 + 1],
                  2 * pos[iEnd * 3 + 2] - pos[iIn * 3 + 2],
                  rad[iEnd]]);
      }
    }

    // 控制点：cp[0]=前外推，cp[1..n]=实点，cp[n+1]=后外推
    const cx = new Float64Array(n + 2), cy = new Float64Array(n + 2);
    const cz = new Float64Array(n + 2), cr = new Float64Array(n + 2);
    cx[0] = ext[0][0]; cy[0] = ext[0][1]; cz[0] = ext[0][2]; cr[0] = ext[0][3];
    for (let i = 0; i < n; i++) {
      cx[i + 1] = pos[(o0 + i) * 3];
      cy[i + 1] = pos[(o0 + i) * 3 + 1];
      cz[i + 1] = pos[(o0 + i) * 3 + 2];
      cr[i + 1] = rad[o0 + i];
    }
    cx[n + 1] = ext[1][0]; cy[n + 1] = ext[1][1]; cz[n + 1] = ext[1][2]; cr[n + 1] = ext[1][3];

    // 每点转角（1 - cos），用来定细分密度
    const turn = new Float64Array(n);
    for (let i = 0; i <= n - 1; i++) {
      const a = i, b2 = i + 1, c = i + 2;      // 实点 i 在 cp 里是 i+1
      let ux = cx[b2] - cx[a], uy = cy[b2] - cy[a], uz = cz[b2] - cz[a];
      let vx = cx[c] - cx[b2], vy = cy[c] - cy[b2], vz = cz[c] - cz[b2];
      const lu = Math.hypot(ux, uy, uz) || 1, lv = Math.hypot(vx, vy, vz) || 1;
      const dot = (ux * vx + uy * vy + uz * vz) / (lu * lv);
      turn[i] = 1 - Math.max(-1, Math.min(1, dot));
    }

    // 细分
    const P = [], R = [];
    for (let j = 0; j < n - 1; j++) {
      const a = j, b2 = j + 1, c = j + 2, d = j + 3;
      const L = Math.hypot(cx[c] - cx[b2], cy[c] - cy[b2], cz[c] - cz[b2]);
      const k = Math.max(1, Math.min(14,
        Math.ceil(L / stepFor(Math.max(turn[j], turn[j + 1])))));
      for (let s = 0; s < k; s++) {
        const t = s / k, t2 = t * t, t3 = t2 * t;
        P.push(
          0.5 * ((2 * cx[b2]) + (-cx[a] + cx[c]) * t +
                 (2 * cx[a] - 5 * cx[b2] + 4 * cx[c] - cx[d]) * t2 +
                 (-cx[a] + 3 * cx[b2] - 3 * cx[c] + cx[d]) * t3),
          0.5 * ((2 * cy[b2]) + (-cy[a] + cy[c]) * t +
                 (2 * cy[a] - 5 * cy[b2] + 4 * cy[c] - cy[d]) * t2 +
                 (-cy[a] + 3 * cy[b2] - 3 * cy[c] + cy[d]) * t3),
          0.5 * ((2 * cz[b2]) + (-cz[a] + cz[c]) * t +
                 (2 * cz[a] - 5 * cz[b2] + 4 * cz[c] - cz[d]) * t2 +
                 (-cz[a] + 3 * cz[b2] - 3 * cz[c] + cz[d]) * t3));
        // 管径同一条样条，逐点渐变；夹住过冲，别让细支被插成负半径
        let r = cat1(cr[a], cr[b2], cr[c], cr[d], t);
        const cap = 1.35 * Math.max(cr[b2], cr[c]);
        R.push(Math.max(0.05, Math.min(r, cap)));
      }
    }
    P.push(cx[n], cy[n], cz[n]);
    R.push(cr[n]);

    const cnt = R.length;
    // 端点所在的节点只连着自己 -> 是真正的末梢，收成锥尖；有邻居的分叉端用浅穹顶
    // （原来是平圆盘，盘子朝后的月牙会露在管腔外面）。根部保持平盘。
    const deg0 = (nodes.get(nodeKey(o0)) || []).length;
    const deg1 = (nodes.get(nodeKey(o1 - 1)) || []).length;
    const isRoot0 = nodeKey(o0) === rootKey;
    const isRoot1 = nodeKey(o1 - 1) === rootKey;
    const lat0 = deg0 <= 1 ? (isRoot0 ? 1 : CAP_LAT_TIP) : CAP_LAT_JOINT;
    const lat1 = deg1 <= 1 ? (isRoot1 ? 1 : CAP_LAT_TIP) : CAP_LAT_JOINT;

    // 截面边数先按收缩前的半径定死：收缩只会变细，不能让它把整条分支的
    // 多边形阶数也带降一档（那等于把管身的棱一起放大）。
    let rmax = 0;
    for (let i = 0; i < cnt; i++) if (R[i] > rmax) rmax = R[i];
    const m = segFor(rmax);

    // 末梢在原有长度内收细，末点不动。
    if (deg0 <= 1 && !isRoot0) taperTip(P, R, cnt, false);
    if (deg1 <= 1 && !isRoot1) taperTip(P, R, cnt, true);
    plan.push({ P: new Float32Array(P), R: new Float32Array(R), cnt, m, lat0, lat1 });
    nv += cnt * m + capVerts(m, lat0) + capVerts(m, lat1);
    ni += 3 * ((cnt - 1) * m * 2 + capTris(m, lat0) + capTris(m, lat1));
  }
  if (!plan.length) throw new Error('中心线没有有效分支');

  // ---------- 3. 分叉处的过渡球 ----------
  //
  // 这里的半径必须按**最细的那条入射分支**来定，不是按最粗的。原因：
  // 骨架节点上的半径来自距离变换，是「两支合并后」的读数，比任一子管都粗。
  // 于是子管一开始就和母管一样粗，两个管面几乎是相切地擦过去，交线是一条
  // 很长的浅交线——光栅化后就是一圈锯齿边的暗色贴片，这才是「节段感」的
  // 真正来源（不是多边形阶数，也不是缺面）。
  // 取最细分支的 1.12 倍：既比子管大，能盖住相切区，又小于母管，不会从母管
  // 管壁里顶出一个包。球面按半径加密（最多 32×16），否则球本身是一颗十来个
  // 像素的多面体疙瘩。
  const BALL_SCALE = 1.12;
  const balls = [];
  for (const arr of nodes.values()) {
    if (arr.length < 3) continue;            // 度 2 的两管同心对接，平盘自己就封住了
    let rMin = Infinity;
    for (const p of arr) if (p.r < rMin) rMin = p.r;
    let sx = 0, sy = 0, sz = 0;
    for (const p of arr) {
      sx += pos[p.iEnd * 3]; sy += pos[p.iEnd * 3 + 1]; sz += pos[p.iEnd * 3 + 2];
    }
    const [lon, lat] = ballFor(rMin);
    balls.push({ x: sx / arr.length, y: sy / arr.length, z: sz / arr.length,
                 r: rMin * BALL_SCALE, lon, lat });
  }
  for (const e of balls) {
    nv += (e.lat + 1) * (e.lon + 1);
    ni += e.lat * e.lon * 6;
  }

  // ---------- 4. 扫掠 ----------
  const P = new Float32Array(nv * 3);
  const NR = new Float32Array(nv * 3);
  const IDX = new Uint32Array(ni);
  let vp = 0, ip = 0;
  const N = [0, 0, 0];

  for (let q = 0; q < plan.length; q++) {
    const { P: cp, R: crad, cnt, m, lat0, lat1 } = plan[q];

    // 切向：端点用单边差分，中间用中心差分
    const tx = new Float32Array(cnt), ty = new Float32Array(cnt), tz = new Float32Array(cnt);
    for (let i = 0; i < cnt; i++) {
      let ax, ay, az;
      if (i === 0) {
        ax = cp[3] - cp[0]; ay = cp[4] - cp[1]; az = cp[5] - cp[2];
      } else if (i === cnt - 1) {
        const a = (i - 1) * 3;
        ax = cp[i * 3] - cp[a]; ay = cp[i * 3 + 1] - cp[a + 1]; az = cp[i * 3 + 2] - cp[a + 2];
      } else {
        const a = (i - 1) * 3;
        ax = cp[(i + 1) * 3] - cp[a];
        ay = cp[(i + 1) * 3 + 1] - cp[a + 1];
        az = cp[(i + 1) * 3 + 2] - cp[a + 2];
      }
      let L = Math.hypot(ax, ay, az);
      if (L < 1e-9) {                        // 重合点：沿用前一个切向
        ax = i ? tx[i - 1] : 1; ay = i ? ty[i - 1] : 0; az = i ? tz[i - 1] : 0;
        L = Math.hypot(ax, ay, az) || 1;
      }
      tx[i] = ax / L; ty[i] = ay / L; tz[i] = az / L;
    }

    const base = vp;
    const n0 = perpTo(tx[0], ty[0], tz[0]);
    N[0] = n0[0]; N[1] = n0[1]; N[2] = n0[2];
    // 端盖要用首尾两个环的正交基，扫掠过程中 N 会被不断旋转，所以先留一份
    let N0x = 0, N0y = 0, N0z = 0, B0x = 0, B0y = 0, B0z = 0;
    let Nlx = 0, Nly = 0, Nlz = 0, Blx = 0, Bly = 0, Blz = 0;
    for (let i = 0; i < cnt; i++) {
      if (i > 0) rotWith(N, tx[i - 1], ty[i - 1], tz[i - 1], tx[i], ty[i], tz[i]);
      // B = T × N
      const bx = ty[i] * N[2] - tz[i] * N[1];
      const by = tz[i] * N[0] - tx[i] * N[2];
      const bz = tx[i] * N[1] - ty[i] * N[0];
      if (i === 0) { N0x = N[0]; N0y = N[1]; N0z = N[2]; B0x = bx; B0y = by; B0z = bz; }
      if (i === cnt - 1) { Nlx = N[0]; Nly = N[1]; Nlz = N[2]; Blx = bx; Bly = by; Blz = bz; }
      const px = cp[i * 3], py = cp[i * 3 + 1], pz = cp[i * 3 + 2];
      const r = crad[i];
      for (let j = 0; j < m; j++) {
        const th = (2 * Math.PI * j) / m;
        const cs = Math.cos(th), sn = Math.sin(th);
        const nx = cs * N[0] + sn * bx;
        const ny = cs * N[1] + sn * by;
        const nz = cs * N[2] + sn * bz;
        P[vp * 3] = px + r * nx;
        P[vp * 3 + 1] = py + r * ny;
        P[vp * 3 + 2] = pz + r * nz;
        NR[vp * 3] = nx; NR[vp * 3 + 1] = ny; NR[vp * 3 + 2] = nz;
        vp++;
      }
    }

    // 侧壁
    for (let i = 0; i < cnt - 1; i++) {
      const r0 = base + i * m, r1 = r0 + m;
      for (let j = 0; j < m; j++) {
        const j2 = (j + 1) % m;
        IDX[ip++] = r0 + j;  IDX[ip++] = r0 + j2; IDX[ip++] = r1 + j2;
        IDX[ip++] = r0 + j;  IDX[ip++] = r1 + j2; IDX[ip++] = r1 + j;
      }
    }

    // 首端盖：末梢用半球收圆，分叉端用浅穹顶
    let rr = buildCap(P, NR, IDX, vp, ip,
                      cp[0], cp[1], cp[2], crad[0], m,
                      -tx[0], -ty[0], -tz[0],
                      N0x, N0y, N0z, B0x, B0y, B0z, base, lat0);
    vp = rr[0]; ip = rr[1];

    // 末端盖
    const ie = (cnt - 1) * 3;
    rr = buildCap(P, NR, IDX, vp, ip,
                  cp[ie], cp[ie + 1], cp[ie + 2], crad[cnt - 1], m,
                  tx[cnt - 1], ty[cnt - 1], tz[cnt - 1],
                  Nlx, Nly, Nlz, Blx, Bly, Blz, base + (cnt - 1) * m, lat1);
    vp = rr[0]; ip = rr[1];
  }

  for (let b = 0; b < balls.length; b++) {
    const e = balls[b];
    const lon = e.lon, lat = e.lat, r = e.r;
    const base = vp;
    for (let a = 0; a <= lat; a++) {
      const phi = (Math.PI * a) / lat;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      for (let j = 0; j <= lon; j++) {
        const th = (2 * Math.PI * j) / lon;
        const nx = sp * Math.cos(th), ny = cp, nz = sp * Math.sin(th);
        NR[vp * 3] = nx; NR[vp * 3 + 1] = ny; NR[vp * 3 + 2] = nz;
        P[vp * 3] = e.x + r * nx;
        P[vp * 3 + 1] = e.y + r * ny;
        P[vp * 3 + 2] = e.z + r * nz;
        vp++;
      }
    }
    for (let a = 0; a < lat; a++) {
      for (let j = 0; j < lon; j++) {
        const i0 = base + a * (lon + 1) + j;
        const i1 = i0 + 1;
        const i2 = i0 + lon + 1;
        const i3 = i2 + 1;
        IDX[ip++] = i0; IDX[ip++] = i1; IDX[ip++] = i2;
        IDX[ip++] = i1; IDX[ip++] = i3; IDX[ip++] = i2;
      }
    }
  }

  if (vp !== nv || ip !== ni) {
    // 计数不匹配会让 Uint32Array 越界写入被静默丢弃（尾部端盖破洞），
    // 这里直接报出来，别让它在画面上变成说不清的「缺一块」。
    console.warn('[tube] 容量不符：顶点 %d/%d 索引 %d/%d', vp, nv, ip, ni);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(P, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(NR, 3));
  geo.setIndex(new THREE.BufferAttribute(IDX, 1));
  geo.computeBoundingSphere();
  geo.computeBoundingBox();
  geo.userData.triangles = ip / 3;
  geo.userData.vertices = vp;
  return geo;
}
