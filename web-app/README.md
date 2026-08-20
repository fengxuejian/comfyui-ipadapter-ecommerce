# AI 电商换图（web-app）

对标「智修 AI 学院 / zxaixueyuan.com」的电商「一键同款」换图网站（路线 A：调用阿里云百炼图像生成 API）。

上传一张**参考图**（竞品主图/详情图）和一张**商品白底图**，AI 自动把商品替换进参考图场景，一键生成风格一致的电商主图。

## 技术栈

- 后端：Python FastAPI + Uvicorn
- 图像生成：阿里云百炼 wan2.7-image（HTTP 直调，无需 GPU）
- 前端：原生 HTML/CSS/JS（无构建步骤）
- 存储：本地文件 + SQLite（订单/每日额度）
- 支付：**留白**（见下文）

## 目录结构

```
web-app/
├── app/
│   ├── main.py              # FastAPI 入口
│   ├── api/
│   │   ├── generate.py      # 上传/创建任务/任务状态/额度查询
│   │   └── orders.py        # 订单查询与支付确认
│   ├── core/config.py       # 配置（.env）
│   ├── models/schemas.py    # 接口模型
│   └── services/
│       ├── image_service.py # 调用 wan2.7 图像生成 API（含 Agent 编排）
│       ├── agent_service.py # AI Agent 增强：光照分析 + 质量校验（反思循环）
│       ├── task_service.py  # 任务队列（单线程 worker）
│       └── order_service.py # 订单 + 每日额度（支付留白）
├── static/                  # 前端页面
├── storage/                 # 上传图/结果图/数据库（运行时生成）
├── .env.example
└── requirements.txt
```

## 快速开始

```powershell
cd web-app

# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
Copy-Item .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY（阿里云百炼控制台创建）

# 3. 启动
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

浏览器打开 http://127.0.0.1:8000 即可使用。

## 成本说明

| 模型 | 单张成本 | 说明 |
| --- | --- | --- |
| wan2.7-image | 0.2 元 | 速度快，推荐起步 |
| wan2.7-image-pro | 0.5 元 | 效果更强 |

输入图片不计费，**失败不扣费**，仅按成功生成的张数计费。建议在 .env 中开启 `FREE_MODE=true` 先行体验。

## AI Agent 增强（光照匹配 + 质量校验）

生成流程内置两个可选 Agent（默认开启，可在 .env 关闭）：

**方案二：光照匹配 Agent**
- 生成前调用 `qwen-vl` 多模态模型分析**参考图**的光照特征（光源方向/光质/色温/阴影/高光/氛围）
- 将结构化光效描述注入提示词，强制生成图打光与参考图一致

**方案三：质量校验 Agent（反思循环）**
- 生成后调用 `qwen-vl` 对结果打分：商品保真度(35%) / 光照一致性(25%) / 融合自然度(20%) / 风格匹配度(10%) / 文字干扰(10%)
- 总分 <80 或模型判定失败时，携带**修正建议**自动重试（默认最多重试 1 次，即最多生成 2 次）
- 保障"产品不变形、光效一致"，显著提升出片成功率

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| ENABLE_LIGHTING_AGENT | true | 光照匹配 Agent 开关 |
| ENABLE_VALIDATION_AGENT | true | 质量校验 Agent 开关 |
| AGENT_MAX_RETRIES | 1 | 反思循环最大重试次数（0=不重试） |
| VISION_MODEL | qwen-vl-max | 视觉分析模型（qwen-vl-plus 更便宜） |

成本：每次 Agent 调用约 0.01~0.05 元；重试会额外产生一次图像生成费用（0.2 元）。生成日志会输出 `[agent]` 前缀的校验结果，方便排查。

## API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | /api/tasks | multipart 上传（ref_image + product_image + prompt + client_id），创建生成任务 |
| GET | /api/tasks/{task_id} | 查询任务状态（pending/processing/succeeded/failed），成功返回 result_url |
| POST | /api/orders/{order_id}/verify | 支付确认（留白实现） |
| GET | /api/orders/{order_id} | 查询订单 |
| GET | /api/usage?client_id=xx | 查询每日剩余免费次数 |

生成流程：`POST /api/tasks` 创建任务和订单 → 轮询 `GET /api/tasks/{id}` → `succeeded` 后展示结果图。

## 支付模块（留白）

当前 `order_service.verify_payment()` 为**占位实现**，任何待支付订单都会被当作已支付。正式商用前需接入：

1. 在 `create_order` 后调用支付宝/微信支付下单接口，返回支付二维码/跳转链接；
2. 配置支付平台异步回调（如 `POST /api/orders/{order_id}/notify`），回调中校验签名后调用 `mark_order_paid`；
3. 将 `verify_payment()` 替换为真实支付状态查询；
4. 生产环境关闭 `.env` 中的 `FREE_MODE`，并设置 `PRICE_PER_IMAGE`。

## 合规提醒

- 请勿直接复刻竞品主图中的版权元素（特定模特、商标、独特构图），只做换背景/换商品等安全操作；
- 上线前需完成 ICP 备案与支付资质（个人可先通过收款码人工发货）；
- 生产环境建议：关闭 CORS 通配、加访问鉴权与速率限制、将任务队列/数据库升级为 Redis/MySQL。
