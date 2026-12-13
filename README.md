# NumPy 图文编码与双向检索（Proj4）

本项目基于 NumPy 和 Pillow 实现 OpenCLIP ViT-B/32 的图文双向检索推理流程。图像编码器沿用 Proj1 的实现，本次主要补全文本编码（`TODO-07`）、图文余弦相似度计算（`TODO-08`）以及对称对比损失（`TODO-09`）。实验全程使用课程提供的预训练权重，不进行参数更新。

## 目录结构

```text
Proj4/
├── README.md                          # 本说明文档
├── .gitignore                         # 排除超限权重、压缩包与编译缓存
├── project4-multimodal-student/       # 代码与 10 组演示数据
│   ├── clip.py                        # CLIP 主类、相似度（TODO-08）与对比损失（TODO-09）
│   ├── text_encoder.py                # 文本编码器与 EOT 池化（TODO-07）
│   ├── image_encoder.py               # 图像编码器（复用 Proj1）
│   ├── helpers.py                     # 数值辅助函数
│   ├── preprocess_image.py            # 图像预处理
│   ├── preprocess_text.py             # 文本 BPE 分词预处理
│   ├── test.py                        # 数值校验与检索命令行入口
│   ├── requirements.txt               # 依赖清单（numpy、pillow）
│   └── demo_data/                     # 10 组精选图文样例与 FP32 参考向量
```

## 环境配置与复现步骤

### 1. 准备权重文件

由于完整权重文件 `openclip.npz`（约 585 MB）超过了 GitHub 单文件 100 MB 的上传限制，本仓库未包含该文件。运行代码前，请先将课程提供的 `openclip.npz` 放入 `project4-multimodal-student/` 目录中。

### 2. 安装依赖并运行校验

要求 Python 3.9 及以上版本，无需 GPU。在 `project4-multimodal-student/` 目录下执行：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
```

### 3. 单条查询与交互检索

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
