// 隐式曲面网格解析：服务端 SDF（锥形胶囊 + smooth-min 并集）+ marching cubes
// 生成后，用 uint16 量化坐标 + uint16 索引打包。相比中心线扫掠，分叉处是真正的
// 圆角过渡，没有「过渡球与管壁相切」那一圈折痕；代价是要多下载约 1 MB 几何体。
//
// 文件布局（小端，见 lung3d_vessels.write_implicit_bin）：
//   8B   magic 'L3DIM01\n'
//   u32  结构数 N
//   每结构：
//     u8   key 长度 K; K 字节 utf8 key
//     3f   lo（包围盒原点 mm，与 GLB 同一坐标系）
//     3f   ext（包围盒尺寸 mm）
//     u32  nverts; u32 ntris; u8 idx_bytes(2|4)
//     u16  量化坐标[3*nverts]（真实坐标 = lo + v/65535*ext）
//     u{idx_bytes} 索引[3*ntris]
import * as THREE from 'three';

const MAGIC = 'L3DIM01\n';

export function parseImplicit(buf) {
  const head = new Uint8Array(buf, 0, 8);
  let mg = '';
  for (let i = 0; i < 8; i++) mg += String.fromCharCode(head[i]);
  if (mg !== MAGIC) throw new Error('不是隐式网格文件');

  const dv = new DataView(buf);
  let o = 8;
  const n = dv.getUint32(o, true);
  o += 4;
  const out = {};

  for (let s = 0; s < n; s++) {
    const kl = dv.getUint8(o); o += 1;
    const key = new TextDecoder().decode(new Uint8Array(buf, o, kl));
    o += kl;
    const lo = [dv.getFloat32(o, true), dv.getFloat32(o + 4, true), dv.getFloat32(o + 8, true)];
    const ext = [dv.getFloat32(o + 12, true), dv.getFloat32(o + 16, true), dv.getFloat32(o + 20, true)];
    const nverts = dv.getUint32(o + 24, true);
    const ntris = dv.getUint32(o + 28, true);
    const ib = dv.getUint8(o + 32);
    o += 33;

    // 坑：直接把 buf 传给类型化数组，只要起始偏移不是元素宽度的整数倍就会抛
    // RangeError（"start offset should be a multiple of 2/4"）。slice 出独立
    // 缓冲区最省心。
    const vraw = buf.slice(o, o + nverts * 6);
    o += nverts * 6;
    const traw = buf.slice(o, o + ntris * 3 * ib);
    o += ntris * 3 * ib;

    out[key] = {
      lo, ext, nverts, ntris,
      verts: new Uint16Array(vraw),
      tris: ib === 2 ? new Uint16Array(traw) : new Uint32Array(traw),
    };
  }
  return out;
}

// 量化坐标 -> 真实毫米坐标。三角形绕向由 marching_cubes 保证已是外向，
// 减面（vtkQuadricDecimation）保持绕向，所以这里不用翻面。
export function buildImplicitGeometry(pl) {
  const { lo, ext, verts, tris } = pl;
  const nv = pl.nverts;
  const pos = new Float32Array(nv * 3);
  const sx = ext[0] / 65535, sy = ext[1] / 65535, sz = ext[2] / 65535;
  for (let i = 0; i < nv; i++) {
    pos[i * 3] = lo[0] + verts[i * 3] * sx;
    pos[i * 3 + 1] = lo[1] + verts[i * 3 + 1] * sy;
    pos[i * 3 + 2] = lo[2] + verts[i * 3 + 2] * sz;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(new THREE.BufferAttribute(tris, 1));
  // 顶点是共享的，computeVertexNormals 会做平滑法线，正好符合血管的圆滑感
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  geo.userData = { vertices: nv, triangles: pl.ntris };
  return geo;
}
