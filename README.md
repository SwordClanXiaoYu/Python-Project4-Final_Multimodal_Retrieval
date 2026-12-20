# Frame / 04 · 图文双向检索

[GitHub 源码](https://github.com/SwordClanXiaoYu/Python-Project4-Final_Multimodal_Retrieval) · [Web 使用说明](project4-multimodal-student/WEB.md) · [课程练习说明](project4-multimodal-student/README.md)

输入 `ice cream`，Frame 会从图库中找出与这段文字最接近的照片。反过来，拖入一张照片，就能查找图库中与它最接近的英文描述。两种查询共用一套 NumPy 实现的 OpenCLIP ViT-B/32 编码器。

![在课程提供的 10 组样例中检索 ice cream，右侧横条展示每组的余弦相似度](project4-multimodal-student/frame-demo.png)

## 本地运行

准备 Python 3.12 和课程提供的 `openclip.npz`（约 585 MB）。将权重放到 `project4-multimodal-student/` 中，与 `web.py` 同级。在仓库根目录运行以下命令。

```bash
cd project4-multimodal-student
python -m pip install -r web-requirements.txt
python web.py
```

看到 Uvicorn 启动成功后，打开 [本地页面](http://127.0.0.1:8040/)。首次启动会编码 10 组样例并缓存向量。Windows 安装依赖后也可以双击 `start-web.cmd`。GitHub 仓库提供源码，检索服务在本机运行。

## 一分钟演示

1. 点击 **Ice cream**。在默认图库中，冰淇淋照片排第一，余弦相似度约为 **0.7043**。分数越高越匹配，它不能直接解释为命中概率。
2. 切换 **Top 3 / 5 / 10**。下方卡片只列出前 K 项，横条保留全库排名。点击浅色横条也能查看前 K 之外的候选项。
3. 把 `demo_data/images/` 中的一张照片拖进搜索框，检查排第一的描述。图搜文从已有描述中检索，不会生成新的图注。
4. 用 **加入图库** 批量导入图片并逐张填写英文描述。在 **管理图库** 中可以多选移出，再次检索时这些条目会被排除。

## 实现与分工

| 文件 | 作用 |
| --- | --- |
| `image_encoder.py`、`text_encoder.py` | 复用项目一的视觉编码器，补全文本 Transformer 和 EOT 池化 |
| `clip.py` | 将两端输出归一化为 512 维向量，计算余弦相似度和对称对比损失 |
| `web.py`、`index.html` | FastAPI 提供检索和图库管理接口，浏览器用原生 JavaScript 绘制可交互排名 |
| `test.py`、`demo_data/` | 命令行入口、10 组图文样例和 FP32 参考向量 |

实验直接使用课程提供的预训练权重，全程不更新参数。Web 代码、界面调试与说明文档使用 Codex 辅助完成。

## 命令行校验

在上述代码目录中运行 `python -B test.py --check`。只运行命令行时，可用 `python -m pip install -r requirements.txt` 安装 NumPy 和 Pillow。

### 单条查询与交互检索

完成校验后，可以分别测试以文搜图、以图搜文或进入交互模式：

```bash
# 以文搜图
python -B test.py --text "a person riding a bicycle"

# 以图搜文
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# 进入交互式检索（输入 q 退出）
python -B test.py --interactive
```

## 实测校验结果

在本地放入 `openclip.npz` 并运行 `python -B test.py --check` 后，程序输出如下：

- **参考向量对齐**：图像与文本编码输出均通过 FP32 参考值容差校验（绝对容差 $5\times10^{-5}$，相对容差 $5\times10^{-4}$）。
- **对称对比损失**：`symmetric CLIP loss = 1.2921942248535493e-05`。
- **十案例双向检索**：10 组精选样例全部通过（`Passed 10/10 curated examples; 10 candidates`），其中文搜图与图搜文首位命中均为 `5/5`。该结果用于核对代码实现，不代表模型在完整数据集上的泛化准确率。

## 致谢

感谢 [BoardUI](https://github.com/BoardUI/boardui) 团队公开组件源码和交互示例。Frame 的统一搜索框借鉴了 BoardUI 的输入组件，搜索时沿边框流动的光带参考了 Composer Loader。按钮反馈和下拉菜单的展开动效也受到了 BoardUI 的启发。这里用原生 HTML、CSS、SVG 和 JavaScript 实现了这些交互。
