# 本地重建 → 按患者姓名归档 → 自动上传小程序

一条命令把 DICOM 病例跑成三维重建、按患者姓名命名归档、推到服务器后端，并生成打开该病例的二维码。

**实测（本机，一例 248 层）**：重建 224 s → 上传包 415 KB → 上传 0.4 s → 云端出 4 个结构网格 4.1 s。
本地全程约 3 分 50 秒，其中网络传输不到 1 秒。

> **当前使用方式（2026-10 起）**：**扫网页二维码为主**。默认 `--qr url`，手机微信扫码直接用内置浏览器打开
> `https://your-domain.example.com/?case=<id>`，不依赖小程序、不用审核发布。
> 二维码**只由本脚本生成**（落在归档目录），网页端不再提供任何出码/分享按钮——网页只负责「看」。
> 小程序**暂不再改动**，定位为「内容管理」：用 `/api/cases` 列表浏览、检索已上传病例。
> 小程序码（`--qr wxacode`）保留为备用入口，日常不用。

---

## 一、这不是新功能，是把已有的三段接起来

生产代码里本来就有这些能力，缺的只是「自动」这一步（以前要手动打开网页、选文件、上传）：

| 已有能力 | 位置 |
|---|---|
| 生成小程序上传包 | `lung3d_reconstruct.py --upload-pack` → `case_dir/upload/lung3d_upload_*.zip` |
| 接收上传并出网格 | `lung3d_api.py` `POST /api/process` |
| 生成小程序码 | `lung3d_api.py` `GET /api/wxacode?case=<id>` |
| 小程序读病例 | `miniprogram/pages/index` → `/api/cases`，`pages/viewer` → `/api/case/{id}` |

本目录的 `lung3d_publish.py` 只做编排：跑重建 → 找包 → 改名归档 → 上传 → 轮询 → 出码 → 写记录。

---

## 二、三个必须知道的约束（改错了会静默出错）

### 1. 上传包里那个文件不能改名，必须叫 `combined.nii.gz`

后端的 `extract_from_case_dir()` 只对 `combined.nii.gz` 这个名字走「按标签拆分」分支（标签 1 动脉 / 2 静脉 / 3 气管 / 5 结节 / 6~10 五个肺叶 / 11 磨玻璃灶）。改名后会落进「单个二值 nii.gz」分支，多个结构被二值化成**一大块**——上传成功、接口不报错，但三维图全糊在一起。

所以：「改名为患者姓名」这件事**不能发生在上传包里**。做法是：

- **上传时**用表单字段 `name=<患者姓名>`，后端写进 `report.json` 的 `name`，小程序列表显示的就是它；
- **本地归档**时把副本改成 `<患者姓名>.nii.gz`，给 Slicer / 长期存档用。

两边都满足，互不干扰。

### 2. 不要打包整个病例目录上传

病例目录根下的 `combined.nii.gz` 是桌面版的完整标签体，还带各器官的分割掩膜，后端会把 `seg_totalseg/` 里能认出的都做成网格、耗时和体积都翻倍。只用 `upload/` 里那个小包（2026-10-25 起已含五个肺叶，标签 6~10）。

### 2.5 血管/气管走「中心线扫掠」，包里多一个 `centerlines.bin`

2026-10-25 起，动脉 / 静脉 / 气管**不再上传三角网格**，改成上传骨架折线 + 每点半径
（`centerlines.bin`，约 240 KB），由网页端 three.js 实时扫掠成圆柱/圆台。

- 效果：管径是解析圆，任意放大都没有多边形棱；折线用跨分支的 Catmull-Rom 样条，
  父管到子管切线连续，末梢用半球帽收圆。
- 体积：这三类原来是 8.8 MB 网格，现在是 240 KB。整个病例从 13 MB 降到 **4.9 MB**，
  后端出图时间 64 s → 41 s。
- 后端识别到 `centerlines.bin` 就会对这三类跳过网格化，结构条目里给
  `"centerline": true` + `"centerline_url"`，`mesh` 为 `null`。
- 想退回三角网格：容器里设 `MESH_CENTERLINE=0` 再重传（这条只影响网页端渲染方式，
  数据包里的 `centerlines.bin` 保留也无害）。
- **小程序端目前不认这个文件**，结构条里血管/气管会是空的（不会崩，只是不显示）。

### 3. 患者姓名有两个来源，内容可能不一样

实测这个病例：DICOM 里是 `Patient A`，目录名是 `XX　00000000`。要做汉字名用 `--name folder`。

---

## 三、用法

```bat
rem 1) 给 DICOM 目录，跑完重建再上传（默认用 DICOM 里的患者姓名）
python lung3d_publish.py --dicom "F:\CT数据\XX　00000000"

rem 2) 用目录名当病例名
python lung3d_publish.py --dicom "F:\..." --name folder

rem 3) 脱敏名（姓 + 检查号后 4 位，例：W**9004）
python lung3d_publish.py --dicom "F:\..." --name mask

rem 4) 已经重建好了，只发布
python lung3d_publish.py --case "E:\lung3d_publish\out_xxx\case_001_S40"

rem 5) 只到打包为止，不上传（安全预演）
python lung3d_publish.py --dicom "F:\..." --dry-run

rem 6) 取码方式：url=网页二维码(默认) / wxacode=小程序码 / both / none
python lung3d_publish.py --case "..." --qr wxacode
python lung3d_publish.py --case "..." --qr both
python lung3d_publish.py --case "..." --qr none
```

也可以把病例文件夹直接拖到 `lung3d_publish.bat` 上。

默认 `--qr url`：出一张普通二维码，微信扫一扫直接打开网页版三维，不依赖小程序（见第四节）。

**产物**

| 路径 | 内容 |
|---|---|
| `E:\lung3d_publish\archive\<姓名>\<姓名>.nii.gz` | 归档副本，已改成患者姓名 |
| `E:\lung3d_publish\archive\<姓名>\<姓名>.report.json` | 同目录的报告 |
| `E:\lung3d_publish\archive\<姓名>\发布记录.json` | case_id、结构体积、上传时间（`ct_params` 指向扫描参数文件） |
| `E:\lung3d_publish\archive\<姓名>\CT扫描参数.json` | DICOM 头里的 CT 扫描参数（管电压/管电流/曝光量/层厚/螺距/CTDIvol/卷积核等；历史病例用 `tools\backfill_ct_params.py` 补） |
| `E:\lung3d_publish\archive\<姓名>\网页二维码_<姓名>_<case_id>.png` | 微信扫一扫直接看三维（**默认，现在就能用**）；图下方写有患者姓名 |
| `E:\lung3d_publish\archive\<姓名>\小程序码_<case_id>.png` | 小程序码（需先修好第五节，`--qr wxacode` 才有） |
| `E:\lung3d_publish\out_<时间戳>\` | 重建中间产物，约 1~2 GB，确认无误后可删 |

---

## 四、两种码：网页二维码（推荐）与小程序码

同一次上传可以出两种码，各自独立：

| | 网页二维码 `/api/qrcode` | 小程序码 `/api/wxacode` |
|---|---|---|
| 扫码后 | 微信内置浏览器打开 H5（three.js 渲染 GLB） | 打开小程序 `pages/viewer` |
| 依赖 | 无（不需要 appid/secret，不需要审核发布） | 需要 appid/secret + 小程序已发布 + 新版镜像 |
| 当前状态 | **可用，已实测** | 40066，需重新部署（见第五节） |
| 谁都能看吗 | 拿到链接/二维码就能看 | 要能打开小程序才能看 |

开关：`--qr url`（默认）/ `wxacode` / `both` / `none`（或旧的 `--no-qr`）。

### 实现原理（三行就能说清）

```
二维码内容 = https://<域名>/?case=<case_id>
服务端      /api/qrcode?case=<id>&base=<域名>   用 segno 画 PNG（error=h，scale=8）
扫码后      index.html → app.js 读 URL 里的 case → GET /api/case/<id>
            → 按 structures[].mesh 拉 /api/mesh/<id>/label_N.glb → 渲染
```

**这条路不需要动云端镜像**——实测线上 `/api/qrcode` 路由存在（返回 `{"error":"数据不存在"}` 而不是 404 Not Found），`segno` 本来就在 `requirements-web.txt` 里。

### 它顺便解决了"多人互相看到"的问题

H5 页面**根本不调用 `/api/cases`**（`web/app.js` 全文没有这个请求），只认 URL 里的 `case`。
所以：

- 没有列表页 → 看不到别人的病例；
- 手里有码才能看 → 一人一码，天然隔离；
- 这比给小程序加 `VIEW_KEY` 更彻底，而且不用改小程序、不用重新发版。

代价是"分发"这件事要自己做：每例生成一张码，发到对应医生的微信里。

### 三个真实限制

1. **`base` 不传会生成死码。** 服务端默认 `http://localhost:8000`，扫码指向手机自己。
   脚本已强制传线上域名（`--web-base` 可覆盖）。这类错误不会报错，只会"扫了打不开"。

2. **`importmap` 兼容性（唯一的技术风险）。** `web/index.html` 用
   `<script type="importmap">` + `type="module"` 加载 three.js，需要
   **iOS Safari 16.4+ / 较新的微信 XWEB 内核**。更老的设备会白屏（不是报错，是空白页）。
   如果院里有旧手机，最稳的是走小程序那条路（原生渲染，不依赖 importmap），
   或者把 three.js 打成单文件 bundle 并去掉 importmap。

3. **7 天后自动失效。** 后端 `CASE_EXPIRE_DAYS` 默认 7 天，到期连病例带网格一起删，
   二维码就变成"数据不存在"。**所以不要把二维码打印出来贴到报告上**，除非把
   `CASE_EXPIRE_DAYS` 调大（控制台环境变量），或依赖本地归档的 nii.gz。

### 实测记录（纯合成数据，不涉及患者）

```
上传 4.3 KB → 出 4 个结构网格 0.6 s
网页二维码 PNG 888 B，与本地同参数复算 md5 一致 → 内容确为预期链接（85 字符）
GET /?case=<id>            → 200 text/html  <title>View3D</title>
GET /api/case/<id>         → 200  name="二维码验证" 4 个结构
GET /api/mesh/<id>/label_1.glb → 200 model/gltf-binary 47856 B  magic=glTF
同一时刻 /api/wxacode      → 40066（对照组）
```

---

## 五、小程序码的 40066：根因是旧镜像，迁移后已恢复

> **现状（2026-10-22 晚，迁移到轻量服务器 `your-domain.example.com` 之后）：已解决。**
> `GET /api/wxacode?case=<id>` 返回 `HTTP 200 / image/jpeg / 101 KB`，
> 响应头 `x-wxacode-mode: unlimited`。说明新服务器跑的 `lung3d_api.py` 是修好的版本。
> 下面保留定位过程，因为同类问题（改了代码但镜像没换）还会再犯。

**现象**：上传、出网格、`/api/cases` 列表全部正常，只有 `/api/wxacode` 返回
`{"errcode": 40066, "errmsg": "invalid url"}`，release / trial / develop 三个版本通道都一样。

**根因（已定位，证据两条）**：

1. `deploy/lung3d-cloudrun.zip` 里的 `lung3d_api.py` 拼的是
   `/wxa/getwxacodeunlimited`——**多了一个 `ed`**，微信没有这个接口。本机 `lung3d_api.py`
   （10-20 14:43 那版）已经改成 `getwxacodeunlimit`，但镜像没重推。
2. 用 `wx_config.json` 里的 appid/secret 从本机直连微信，同样的参数**能正常出图**（88 KB）。
   说明凭证有效、页面存在、参数正确，失败只可能来自云端跑的那份代码。

另外 40066 这个码极具误导性，会让人以为是「页面不存在 / 小程序没发布 / 没备案」——
代码注释里也记了这个坑。

**修法**（看你当初用哪条部署路线，关键是 `lung3d_api.py` 必须是最新那份）

```powershell
cd C:\Users\USERNAME\AppData\Local\Programs\Lung3D

# A. 镜像路线（Dockerfile 里 COPY lung3d_api.py，直接带上当前文件）
.\deploy\build_push.ps1        # docker build → tag → push
# 云托管控制台 → 服务 → 部署新版本 / 重启

# B. 代码包路线（打成 zip 再在控制台上传）
.\deploy\package_code.ps1      # 生成包含最新 lung3d_api.py 的 zip
# 云托管控制台 → 上传代码包 → 部署
```

`package_code.ps1` 只是打包，**不会**把改动推上去；只跑它而没重新部署，等于没改。

推完用这个验证（不用等真病例）：

```bash
curl "https://your-domain.example.com/api/wxacode?case=<任一已有case_id>" -o qr.png
```

出 PNG 就通了；还是 JSON 就说明镜像没换成功。修好之后本脚本无需改动。

---

## 六、姓名照传；顺手补上了病例列表的口令门禁

姓名必须上——每个人看不同的重建结果，没有名字必然搞错。所以 `--name real`（默认）
就是对的。

补的是另一半：**后端 `/api/cases` 原本零鉴权**，小程序首页 `index.js` 一句
`wx.request({url: BASE + '/api/cases'})` 不带任何凭证，返回全库病例；列表项还带
`case_id`，点一下就进 `pages/viewer`。也就是说，名字防住了"认错自己的"，却没挡住
"看到别人的"——尤其小程序一旦发布，任何微信用户搜到就能打开。

**已实施（`lung3d_api.py` 114 行 / 941 行，另加小程序两行）**

```python
VIEW_KEY = (os.environ.get("VIEW_KEY") or "").strip()   # 留空 = 不校验，行为同旧版

@app.get("/api/cases")
def list_cases(key: str = ""):
    if VIEW_KEY and key != VIEW_KEY:
        return []
    ...
```

```js
// miniprogram/config.js
VIEW_KEY: '',
// pages/index/index.js
url: BASE + '/api/cases' + (VIEW_KEY ? '?key=' + encodeURIComponent(VIEW_KEY) : ''),
```

**自检结果**（`_selftest_viewkey.py`，本地起服务实测 6 项全过）

| 场景 | 结果 |
|---|---|
| 不设 `VIEW_KEY` | 照常返回列表（与旧行为一致） |
| 设了 `VIEW_KEY`，不带 key / key 错 | 返回 `[]` |
| 设了 `VIEW_KEY`，key 对 | 正常返回列表 |
| `/api/case/{id}`、`/api/mesh/...` | 不受影响，深链和小程序码照样直达 |

**启用只需三步**

1. 云托管控制台 → 服务设置 → 环境变量：`VIEW_KEY=<你的口令>`；
2. `miniprogram/config.js` 里 `VIEW_KEY` 填同一个值；
3. 重新部署镜像 + 小程序重新上传一个版本。

不配 `VIEW_KEY` 时功能完全不变，可以先只推镜像、后补口令。

**局限**：小程序包能被反编译，口令不是硬墙，挡的是"搜到小程序就翻一遍"。
另外单个病例仍靠 `case_id` 不可枚举（时间戳 + 6 位随机）保护——本院医生场景够用；
若将来要"患者只能看自己的"，得改成按 `openid` 绑定病例。

改动前的原始文件留了备份：`lung3d_api.py.bak_viewkey_20261022`、
`miniprogram/config.js.bak_viewkey`、`miniprogram/pages/index/index.js.bak_viewkey`。

---

## 七、文件

| 文件 | 说明 |
|---|---|
| `lung3d_publish.py` | 主脚本，纯标准库（读 DICOM 头时借用 Lung3D 的 .venv） |
| `lung3d_publish.bat` | 拖拽入口 |
| `_make_fake_nii.py` | 造一例合成 4 标签体积（64³），验证云端/二维码链路用，不含任何患者数据 |
| `_selftest_viewkey.py` | `VIEW_KEY` 门禁的本地自检（6 项） |

没有改 `lung3d_reconstruct.py` 一行代码。`lung3d_api.py` 与小程序只动过 `VIEW_KEY` 门禁
（第六节，均有 `.bak_viewkey` 备份），与二维码相关的接口都是原生的。

---

## 八、手机端界面修复（2026-10-22）

扫码看三维这条路上线后，手机端反馈两个现象。查下来是 `web/` 里三处 CSS/JS 的问题，
**与后端、与二维码都无关**。

### 现象与根因

| 现象 | 根因 |
|---|---|
| 三维图像显示在屏幕最下方 | 手机媒体查询里 `#app` 改成 `flex-direction: column`，但 DOM 顺序是 sidebar 在前、viewport 在后，于是模型被挤到最底部，而且先看到的是"点击选择文件" |
| 结构列表被公安备案遮挡 | `.site-footer` 是 `position: sticky; bottom: 0`，贴在侧栏滚动区底部浮着，把"气管 / 肺结节"和整行按钮盖住 |

另外还查出两个副作用：

- 侧栏内容 404px，可视只有 338px（`max-height: 42vh`），底部约 66px 永远被挤出去；
- `--window-size=390` 在 Windows 上实测渲染成 **504px**（Chrome 最小窗口约 500px），
  截图 PNG 却是 390 宽，右边 114px 被裁 —— **所以"第三个按钮被切掉"是截图工具的假象**，
  真实手机上三个按钮右边缘在 376px，完整可见。这一点值得记下来，否则会去修一个不存在的 bug。

### 改了什么（`web/style.css`、`web/index.html`、`web/app.js`）

1. `#app` 高度加 `100dvh`（回退 `100vh`），避免手机地址栏导致高度算错。
2. 手机端 `#viewport { order: -1 }` —— **三维在上、信息在下**，第一眼就是模型。
3. 手机端 `.site-footer` 改 `position: static`，备案号变成一行 inline，**不再浮着遮挡**；
   同时加 `env(safe-area-inset-bottom)` 适配 iPhone 底部横条。
4. 侧栏比例 40vh → 46vh：844 高屏上内容 362px / 可视 363px，**四个结构正好一屏不用滚**。
5. 新增 `view-mode`：URL 带 `?case=` 时给 `body` 加类，手机端隐藏**上传框、`＋`上传按钮、
   "生成小程序码"按钮和顶部大标题**（扫码进来的页面不该出现这些）。
6. 矮屏单独处理：`max-height ≤ 720px` 时侧栏 52vh；`≤ 620px` 时 58vh + 按钮行吸底。
7. `fitCamera()` 原来固定 `dist = maxDim * 1.9`，改成按当前宽高比算
   `maxDim / (2·tan(fov/2)·min(1,aspect)) * 1.15`，**宽屏下模型明显变大、且不裁切**。

### 实测（本地起后端 + 真实病例，Chrome headless，iframe 固定尺寸避坑）

| 尺寸 | 3D 区 | 侧栏 | 结果 |
|---|---|---|---|
| 390×844 | 481 px (57%) | 363 px / 内容 362 px | 四结构 + 三按钮 + 备案号全显示，无需滚动 |
| 375×667 | 320 px (48%) | 347 px | 同上 |
| 320×568 | 227 px (40%) | 329 px | 按钮吸底，tips 隐藏，备案号可见 |
| 1440×900 | — | 300 px | 桌面端不受影响，上传框和按钮照常 |

### 实拍（线上，2026-10-22 23:08，puppeteer 按真实设备尺寸 2x）

`https://your-domain.example.com/?case=<CASE_ID>` 部署后直接渲染：

| 截图 | 尺寸 | 3D 区 | 结构条 |
|---|---|---|---|
| `_shots\m390.png` | 390×844 | 637 px (75%) | 并排，scrollW 612 / clientW 366，可横滑 |
| `_shots\m320.png` | 320×568 | 389 px (68%) | 并排，scrollW 612 / clientW 296，可横滑 |
| `_shots\desk.png` | 1440×900 | 1140×900 | 竖向列表不变 |

> 三个坑记一下：
> 1. headless Chrome 用 `--virtual-time-budget` 时**不推进 `requestAnimationFrame`**，
>    WebGL 画布是黑的但 DOM/数据正常，会被误判成"页面坏了"；
> 2. `--window-size=390` 在 Windows 会被钳到约 504px，输出 PNG 却按 390 裁，右侧内容"消失"；
> 3. `file://` 里的跨域 iframe 也截不完整。
>
> 结论：用 puppeteer 的 `setViewport({width:390, isMobile:true})`，
> 脚本在 `C:\Users\USERNAME\.workbuddy\binaries\node\workspace\{shot,metrics}.mjs`。

### 部署（2026-10-22 已实际执行并验证）

服务器：`root@YOUR_SERVER_IP`（腾讯云轻量，Ubuntu，nginx 1.24 反代 → 容器 `lung3d-web:8000`）。
**web 是打进镜像的**（`Dockerfile` 里 `COPY web ./web`），所以只 `docker cp` 进容器会在
下次重建时丢掉。这次做了三件事：

**1. 文件落到宿主机构建目录**

```bash
scp index.html style.css app.js root@YOUR_SERVER_IP:/tmp/
ssh root@YOUR_SERVER_IP
cd /opt/lung3d/build
cp -a web web.bak_20261022          # 备份，回滚用
cp -f /tmp/index.html /tmp/style.css /tmp/app.js web/
```

**2. 给 compose 加只读挂载，让前端不再依赖重建镜像**

```yaml
# /opt/lung3d/docker-compose.yml
volumes:
  - /data/lung3d/cases:/data/cases
  - /opt/lung3d/build/web:/app/web:ro     # 新增
```

```bash
cd /opt/lung3d && docker compose up -d     # 容器 Recreate，约 5 秒
```

从此改样式只需覆盖 `/opt/lung3d/build/web/` 下的文件，**连容器都不用重启**。
代价要记住：镜像里的 `/app/web` 被宿主机目录覆盖，以后改前端改宿主机这份，别改镜像。

**3. 解决缓存（这步不做，前两步等于白做）**

nginx 对 `js|css|glb|png` 配了 `expires 7d` + `Cache-Control: max-age=604800`。
只覆盖文件不改引用，**已经打开过页面的手机和微信会继续用旧 CSS 最多 7 天**。
所以：

- `index.html` 里的引用带版本号：`style.css?v=20261022b`、`app.js?v=20261022b`；
- nginx 对 HTML 与接口加 `add_header Cache-Control "no-cache, must-revalidate" always;`，
  否则浏览器会按 `Last-Modified` 做启发式缓存，连 HTML 本身都可能是旧的。

```bash
cp -a /etc/nginx/conf.d/lung3d.conf /etc/nginx/conf.d/lung3d.conf.bak_20261022
# 在 location / 里加 add_header Cache-Control "no-cache, must-revalidate" always;
nginx -t && systemctl reload nginx
```

**以后改前端的最短路径**（三种情形都验证过）：改本地文件 → `scp` 到
`/opt/lung3d/build/web/` → **把 `index.html` 里的 `?v=` 加一** → 手机重新扫码。

**回滚**：`/opt/lung3d/build/web.bak_20261022/`（服务器端）；本地留了
`E:\lung3d_publish\_backup_web\*.bak_layout`；compose 与 nginx 配置也各有一份 `.bak_*`。

---

## 九、手机端结构列表改为底部横排（2026-10-22 23:00）

**需求**：各结构的列表并排放在手机屏幕**最底端**，宽度不够就横向滑动。

### 布局怎么变的

原来是"3D 占上半屏 + 侧栏整块落到下半屏"，结构列表竖着排，占 4 行。现在改成
**3D 占满、底部一条胶囊控制条**，结构项并排一行：

```
┌─────────────────────────┐
│                         │
│         3D 视图          │   flex:1，390×844 上占 637px（75%）
│                         │
├─────────────────────────┤
│ XX 00000000          │   病例名（14px）
│ 512×512×247 | 体素 …     │   尺寸（10px）
│ 触屏：单指旋转…           │   提示（10px，≤620px 高的屏自动隐藏）
│ [复位视角][全部显示][全部隐藏] │   按钮行（12px）
│ ● 肺动脉129.4 cm³ 100% ● 肺静脉…│  ← 结构条：并排 + 横向滑动，右侧是透明度角标
│ 陕ICP备… 陕公网安备…        │   9px 一行（合规要求，压在最后）
└─────────────────────────┘
```

### 关键实现

1. 结构条 `#struct-list` 在手机媒体查询里改成 `flex-direction: row`：
   ```css
   #struct-list { flex-direction: row; overflow-x: auto; scroll-snap-type: x proximity;
                  scrollbar-width: none; }      /* 隐藏滚动条但保留滑动 */
   #struct-list::-webkit-scrollbar { display: none; }
   .struct { flex: 0 0 auto; white-space: nowrap; min-height: 38px; }
   ```
   `flex: 0 0 auto` 是关键——不加的话 chip 会被压扁，名字折行，就不成"并排"了。

2. **顺序用 `order` 调，不动 DOM**：`#case-panel` 本来就是 flex column，
   手机端给 `.case-head:0 / .case-meta:1 / .tips:2 / .btn-row:3 / #struct-list:4`，
   结构条就落到最下面。桌面端完全不受影响。

3. **溢出淡出提示**（`app.js` 末尾 `chipFadeHint()`，约 20 行）：
   给 `#struct-list` 加 `fade-r` / `fade-l` 类，CSS 用 `mask-image` 在边缘做渐隐。
   判据是 `scrollWidth - clientWidth` 与 `scrollLeft`：还有没滑到的内容才淡出，
   滑到头就取消。用 `MutationObserver` 跟进结构项逐个插入导致的宽度变化。
   **不加这个，右侧的 chip 会被硬切成半截字，看着像截断而不是"还能滑"。**

4. 备案号从 `sticky` 改为静态并压到 9px 一行；侧栏不再固定 `max-height`，
   高度由内容决定，彻底避免上一版"内容比可视区高 66px 被挤出"的问题。

### 为什么不必担心竖向空间

结构条只占一行（38px），**病例结构再多也不会把底部撑高**——多个结构在横向滑动里排队。
所以极矮屏（320×568）上 3D 仍有 68% 高度，没有出现需要竖向滚动的场景。

### 触控细节

- chip 高 38px（原 33px），整块 `label` 可点，等于点一下就能开关该结构；
- `-webkit-overflow-scrolling: touch` + `scroll-snap-type: x proximity`，滑动跟手、停下会轻微吸附；
- 结构条隐藏滚动条，避免在 iOS 上出现一条常驻灰条。

### 部署

与第八节同一套：改 `/opt/lung3d/build/web/{style.css,app.js,index.html}` 三个文件，
**记得把 `index.html` 里的 `?v=` 加一**（这次到 `20261022e`）。
本次涉及 `style.css` + `app.js` + `index.html`，已部署并线上验证。
