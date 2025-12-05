# 文献计量智能主题建模系统

## 项目概述

本项目是一个基于大语言模型（LLM）的文献计量分析系统，能够自动对学术文献进行主题聚类、标注和一致性验证。系统结合了传统的文本嵌入技术（Sentence Transformers）、降维算法（UMAP）、聚类算法（K-Means）以及多种大语言模型（DeepSeek、Qwen、腾讯混元）的智能标注能力，实现对学术文献主题的多层次、高一致性分析。

## 核心功能

1. **智能主题聚类**：使用Sentence Transformers生成文本嵌入，通过UMAP降维和K-Means聚类，自动将文献划分为多个主题簇
2. **多模型交叉标注**：利用多个LLM（DeepSeek、Qwen等）对每个主题簇进行独立标注，确保标注的多样性和可靠性
3. **一致性验证**：通过Krippendorff's Alpha系数评估不同模型标注结果的一致性
4. **主题层次化**：将细粒度主题归纳为高层次研究领域，形成层级化的主题结构
5. **结果可视化与导出**：生成包含完整标注信息的CSV文件和JSON格式的元数据

## 系统架构

```
数据加载 → 文本嵌入 → 降维 → 聚类 → 关键词提取 → LLM标注 → 一致性计算 → 高级主题归纳 → 结果导出
```

## 安装与配置

### 环境要求

- Python 3.9
- 推荐使用虚拟环境（conda或venv）

### 依赖安装

```bash
pip install -r requirements.txt
```

### API密钥配置

1. 创建`config.ini`配置文件：

```ini
[API_KEYS]
deepseek = your_deepseek_api_key
qwen = your_qwen_api_key
hunyuan_secret_id = your_hunyuan_secret_id
hunyuan_secret_key = your_hunyuan_secret_key

[PARAMETERS]
data_dir = ./data
filename = LLM_bibliometric_merged.csv
n_clusters = 20
model_name = all-MiniLM-L6-v2
n_components = 10
n_neighbors = 15
min_dist = 0.1
n_terms = 10
cache_dir = ./cache
results_dir = ./results
n_high_level_topics = 8
n_max_annotate_words = 7
```

### 数据准备

将待分析的文献数据保存为CSV格式，放置在`data`目录下。数据文件应包含以下字段：

#### 必需字段
- `Title`: 文献标题
- `Abstract`: 文献摘要
- `ID`: 文献唯一标识符（可选，如不存在会自动生成）

## 运行系统

### 基本运行

```bash
HF_ENDPOINT=https://hf-mirror.com python run.py
```

### 参数说明

系统支持通过`config.ini`文件调整以下参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `n_clusters` | K-Means聚类数量 | 20 |
| `model_name` | 文本嵌入模型 | all-MiniLM-L6-v2 |
| `n_components` | UMAP降维维度 | 10 |
| `n_neighbors` | UMAP邻居数 | 15 |
| `min_dist` | UMAP最小距离 | 0.1 |
| `n_terms` | 每个主题提取的关键词数量 | 10 |
| `n_high_level_topics` | 高级主题数量 | 8 |

## 输出结果

### 文件结构

```
results/
├── LLM_bibliometric_clustered.csv          # 细粒度聚类结果
├── LLM_bibliometric_clustered_with_X_high_level_topics.csv  # 包含高级主题的结果
└── cluster_results.json                    # 聚类元数据

logs/
└── bibliometric_analysis_YYYYMMDD_HHMMSS.log  # 运行日志

cache/
├── sentence_embeddings.npy                 # 文本嵌入缓存
├── reduced_embeddings.npy                  # 降维结果缓存
└── [其他缓存文件]
```

### 结果文件说明

#### LLM_bibliometric_clustered_with_X_high_level_topics.csv 文件包含以下字段：

| 字段 | 说明 |
|------|------|
| `ID` | 文献唯一标识符 |
| `Title` | 文献标题 |
| `Abstract` | 文献摘要 |
| `cluster` | 细粒度主题簇编号（0-n_clusters-1） |
| `deepseek-chat_annotations` | DeepSeek模型标注的主题标签 |
| `deepseek-chat_confidences` | DeepSeek标注置信度（0-1） |
| `qwen-turbo_annotations` | Qwen模型标注的主题标签 |
| `qwen-turbo_confidences` | Qwen标注置信度（0-1） |
| `topic` | 最终合并后的主题标签（选择置信度更高的标注） |
| `high_level_topic` | 归纳后的高级主题标签 |

#### Jcluster_results.json  文件包含：
- 各簇的关键词
- 各模型的标注结果及置信度
- 聚类质量指标（轮廓系数）
- 模型间一致性指标（Krippendorff's Alpha）

## 适用场景与数据要求

### 适用数据类型
1. **学术文献**：论文、专利、技术报告等
2. **新闻文章**：新闻稿件、评论文章
3. **社交媒体内容**：带有较长文本的帖子、博客文章
4. **产品描述**：电商平台的产品描述文本

### 文本要求
- **语言**：主要为英文，中文需要调整嵌入模型
- **长度**：建议每篇文档有至少100字符的内容
- **数量**：建议至少500篇文档以获得有意义的聚类
- **格式**：CSV格式，UTF-8编码

### 推荐领域
1. **科研文献分析**：发现新兴研究方向、跟踪学科发展
2. **专利分析**：识别技术热点、分析技术演化
3. **市场研究**：分析产品评论、识别消费者关注点
4. **内容管理**：自动分类大量文档、构建知识图谱

## 算法实现细节

### 1. 文本嵌入
使用预训练的Sentence Transformer模型将文本转换为高维向量表示，捕获语义信息。

### 2. 降维处理
采用UMAP算法将高维嵌入降至低维空间，保留局部和全局结构，便于后续聚类。

### 3. 聚类算法
使用K-Means进行文档聚类，通过轮廓系数评估聚类质量。

### 4. 主题标注
- **关键词提取**：使用c-TF-IDF方法提取每个簇的代表性关键词
- **LLM标注**：结合关键词和代表性文档，由多个LLM独立生成主题标签
- **去重机制**：确保不同簇的标签具有区分性

### 5. 一致性验证
计算Krippendorff's Alpha系数，评估不同模型标注结果的一致性，确保主题标签的可靠性。

### 6. 高级主题归纳
采用两阶段方法：
1. 使用嵌入+K-Means将细粒度主题聚类为中层主题
2. 使用LLM将中层主题归纳为高级研究主题

## 性能与优化

### 缓存机制
- 嵌入结果缓存：避免重复计算
- LLM响应缓存：节省API调用成本
- 中间结果缓存：支持断点续跑

### 并行处理
- 文档嵌入：批量处理
- LLM调用：异步请求（可进一步优化）

### 内存优化
- 使用稀疏矩阵存储TF-IDF结果
- 分块处理大规模数据集

## 扩展与定制

### 添加新模型
1. 在`call_*_api`函数中添加新的API调用函数
2. 更新`load_config`函数以读取新的API密钥
3. 修改`annotate_clusters`函数以支持新模型

### 调整聚类参数
通过修改`config.ini`中的参数：
- 调整`n_clusters`改变主题粒度
- 调整`n_components`改变降维程度
- 调整`n_neighbors`和`min_dist`优化UMAP结果

### 多语言支持
1. 更换适合目标语言的Sentence Transformer模型
2. 调整TF-IDF向量器的停用词列表
3. 使用支持目标语言的LLM进行标注

## 常见问题

### Q: 运行速度太慢
A: 
1. 启用缓存机制
2. 减少`n_clusters`参数
3. 使用更小的嵌入模型

### Q: 聚类效果不佳
A:
1. 检查数据质量，确保文本长度足够
2. 调整UMAP参数（`n_neighbors`、`min_dist`）
3. 尝试不同的嵌入模型

### Q: API调用失败
A:
1. 检查API密钥配置
2. 确保网络连接正常
3. 查看API服务的可用性状态

### Q: 内存不足
A:
1. 减少数据集大小
2. 降低`n_components`参数
3. 启用分批处理（需要代码调整）

## 引用与致谢

本项目基于以下开源技术构建：
- Sentence Transformers (https://github.com/UKPLab/sentence-transformers)
- UMAP (https://github.com/lmcinnes/umap)
- scikit-learn (https://scikit-learn.org/)

API服务提供商：
- DeepSeek (https://platform.deepseek.com/)
- 阿里云百炼/Qwen (https://dashscope.aliyuncs.com/)
- 腾讯云混元 (https://cloud.tencent.com/product/hunyuan)

## 许可证

本项目仅供学术研究使用。使用商业API服务时，请遵守相关服务条款。代码部分遵循MIT许可证。

## 作者与贡献

如有问题或建议，请提交Issue或联系项目维护者。

---

*注意：使用LLM API会产生费用，请在使用前了解各服务的计费标准。建议在本地先进行小规模测试，确认结果符合预期后再进行大规模分析。*