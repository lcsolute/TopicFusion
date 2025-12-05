from uuid import uuid4
import pandas as pd
import numpy as np
import os
import time
from tqdm import tqdm
import requests
import json
import configparser
import hashlib
import hmac
from collections import defaultdict
from pathlib import Path

# 文本处理与嵌入
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 降维与聚类
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns

# 一致性计算
import krippendorff
import logging
import sys
from datetime import datetime

# 腾讯混元SDK
from tencentcloud.common import credential
from tencentcloud.common.profile.client_profile import ClientProfile
from tencentcloud.common.profile.http_profile import HttpProfile
from tencentcloud.hunyuan.v20230901 import hunyuan_client, models

# --- 在文件开头添加日志配置函数 ---
def setup_logging(log_dir="logs", log_level=logging.INFO):
    """
    配置日志系统
    
    Args:
        log_dir: 日志目录
        log_level: 日志级别
    """
    # 创建日志目录
    log_dir_path = Path(log_dir)
    if not log_dir_path.exists():
        log_dir_path.mkdir(parents=True)
    
    # 生成日志文件名（带时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir_path / f"bibliometric_analysis_{timestamp}.log"
    
    # 配置根日志记录器
    logger = logging.getLogger()
    logger.setLevel(log_level)
    
    # 清除已有的处理器
    logger.handlers.clear()
    
    # 创建格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger

# 设置随机种子以确保可重复性
np.random.seed(42)

# --- 通用API调用函数 ---

def call_deepseek_api(prompt, api_key, model="deepseek-chat", logprobs=True, timeout=30):
    """调用DeepSeek API并返回内容和置信度"""
    try:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        data = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1, # 降低温度以获得更确定性的输出
            "logprobs": True # 请求对数概率
        }
        response = requests.post("https://api.deepseek.com/v1/chat/completions", headers=headers, json=data, timeout=timeout)
        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content'].strip()
            # 计算平均对数概率作为置信度的代理
            logprobs = result['choices'][0].get('logprobs', {}).get('content', [])
            if logprobs:
                avg_logprob = sum(lp['logprob'] for lp in logprobs) / len(logprobs)
                confidence = np.exp(avg_logprob) # 将对数概率转换为概率
            else:
                confidence = 0.0
            return content, confidence
        else:
            logger.info(f"DeepSeek API请求失败，状态码: {response.status_code}")
            return None, 0.0
    except Exception as e:
        logger.info(f"调用DeepSeek API时出错: {str(e)}")
        return None, 0.0



def call_qwen_api(prompt, api_key, model="qwen-turbo", timeout=30, logprobs=True):
    """
    调用阿里千问（百炼 DashScope）API，返回生成内容和置信度。
    置信度基于输出 token 的平均 logprob 指数化计算。

    Args:
        prompt (str): 用户输入的文本提示。
        api_key (str): 阿里百炼 DashScope API Key，形如 sk-xxx。
        model (str): 使用的模型名，例如 "qwen-turbo"。

    Returns:
        tuple: (content:str, confidence:float)
    """
    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "input": {
            "messages": [
                {"role": "user", "content": prompt}
            ]
        },
        "parameters": {
            "result_format": "message",   # 只返回文本内容
            "logprobs": logprobs        # 请求返回 logprobs
        }
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)

        if response.status_code != 200:
            logger.info(f"千问API请求失败，状态码: {response.status_code}，内容: {response.text}")
            return None, 0.0
        response.encoding = 'utf-8'

        result = response.json()

        choices = result.get("output", {}).get("choices", [])
        if not choices or "message" not in choices[0]:
            logger.info("千问API响应格式异常，缺少choices或message字段")
            return None, 0.0

        content = choices[0]["message"]["content"].strip()

        logprobs = choices[0].get("logprobs", {})
        logprobs_content = logprobs.get("content", [])

        if logprobs_content:
            avg_logprob = np.mean([item['logprob'] for item in logprobs_content])
            confidence = float(np.exp(avg_logprob))
        else:
            confidence = 0.0

        return content, confidence


    except Exception as e:
        logger.info(f"调用千问API异常: {str(e)}")
        return None, 0.0


def call_hunyuan_sdk(prompt, creds, model="hunyuan-lite"):
    """使用腾讯云SDK调用混元API并返回内容和置信度"""
    try:
        cred = credential.Credential(creds['secret_id'], creds['secret_key'])
        httpProfile = HttpProfile(endpoint="hunyuan.tencentcloudapi.com")
        clientProfile = ClientProfile(httpProfile=httpProfile)
        client = hunyuan_client.HunyuanClient(cred, "ap-beijing", clientProfile)
        
        req = models.ChatCompletionsRequest()
        params = {
            "Model": model,
            "Messages": [{"Role": "user", "Content": prompt}],
            "Temperature": 0.1,
        }
        req.from_json_string(json.dumps(params))
        resp = client.ChatCompletions(req)
        logger.info(resp)
        response_json = json.loads(resp.to_json_string())
        content = response_json['Choices'][0]['Message']['Content'].strip()
        
        # 混元API不直接提供token-level的置信度，我们使用一个基于响应质量的启发式方法
        # 这里我们返回一个中等置信度，实际应用中可能需要更复杂的逻辑
        confidence = 0 
        return content, confidence

    except Exception as e:
        logger.info(f"调用腾讯混元SDK时出错: {str(e)}")
        return None, 0.0

# --- 核心功能函数 ---

def load_config(config_file='config.ini'):
    """从配置文件中读取配置参数"""
    config = configparser.ConfigParser()
    config.read(config_file)
    api_keys = {
        'hunyuan': {
            'secret_id': config.get('API_KEYS', 'hunyuan_secret_id', fallback=None),
            'secret_key': config.get('API_KEYS', 'hunyuan_secret_key', fallback=None)
        },
        'deepseek': config.get('API_KEYS', 'deepseek', fallback=None),
        'qwen': config.get('API_KEYS', 'qwen', fallback=None)
    }
    params = {
        'data_dir': config.get('PARAMETERS', 'data_dir', fallback='./data'),
        'filename': config.get('PARAMETERS', 'filename', fallback='LLM_bibliometric_merged.csv'),
        'n_clusters': config.getint('PARAMETERS', 'n_clusters', fallback=20),
        'model_name': config.get('PARAMETERS', 'model_name', fallback='all-MiniLM-L6-v2'),
        'n_components': config.getint('PARAMETERS', 'n_components', fallback=10),
        'n_neighbors': config.getint('PARAMETERS', 'n_neighbors', fallback=15),
        'min_dist': config.getfloat('PARAMETERS', 'min_dist', fallback=0.1),
        'n_terms': config.getint('PARAMETERS', 'n_terms', fallback=10),
        'cache_dir': config.get('PARAMETERS', 'cache_dir', fallback=None),
        'results_dir': config.get('PARAMETERS', 'results_dir', fallback=None),
        'n_high_level_topics': config.getint('PARAMETERS', 'n_high_level_topics', fallback=8),
        'n_max_annotate_words': config.getint('PARAMETERS', 'n_max_annotate_words', fallback=8),
    }
    return api_keys, params

def load_and_filter_data(file_path):
    """读取并筛选数据"""
    logger.info("正在加载数据...")
    df = pd.read_csv(file_path)
    df['Title'] = df['Title'].astype(str)
    df['Abstract'] = df['Abstract'].astype(str)
    if 'ID' not in df.columns and 'id' not in df.columns and 'Id' not in df.columns:
        df['ID'] = range(1, len(df) + 1)
    elif 'id' in df.columns: df['ID'] = df['id']
    elif 'Id' in df.columns: df['ID'] = df['Id']
    
    df_filtered = df[(df['Title'] != 'nan') & (df['Abstract'] != 'nan') & 
                     (df['Title'].str.strip() != '') & (df['Abstract'].str.strip() != '')]
    logger.info(f"原始数据量: {len(df)}, 筛选后数据量: {len(df_filtered)}")
    return df_filtered

def get_sentence_embeddings(df, model_name='all-MiniLM-L6-v2'):
    """生成句子嵌入"""
    logger.info(f"正在使用 {model_name} 模型生成句子嵌入...")
    df['text'] = df['Title'] + '. ' + df['Abstract']
    model = SentenceTransformer(model_name)
    embeddings = model.encode(df['text'].tolist(), show_progress_bar=True)
    logger.info(f"嵌入维度: {embeddings.shape}")
    return embeddings

def reduce_dimensions(embeddings, n_components=10, n_neighbors=15, min_dist=0.1):
    """使用UMAP降维"""
    logger.info(f"正在使用UMAP降维到 {n_components} 维...")
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, metric='cosine', n_jobs=1, random_state=42)
    embeddings_reduced = reducer.fit_transform(embeddings)
    logger.info(f"降维后维度: {embeddings_reduced.shape}")
    return embeddings_reduced, reducer

def cluster_documents(embeddings_reduced, n_clusters=20):
    """使用K-Means聚类"""
    logger.info(f"正在使用K-Means进行聚类，聚类数: {n_clusters}...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings_reduced)
    logger.info(f"聚类完成，共 {n_clusters} 个簇")
    return cluster_labels, kmeans

def evaluate_clustering(embeddings_reduced, cluster_labels):
    """计算聚类效果指标"""
    logger.info("正在计算聚类效果指标...")
    silhouette_avg = silhouette_score(embeddings_reduced, cluster_labels)
    logger.info(f"轮廓系数: {silhouette_avg:.4f}")
    unique, counts = np.unique(cluster_labels, return_counts=True)
    cluster_sizes = dict(zip(unique, counts))
    # logger.info("各簇大小:", cluster_sizes)
    return silhouette_avg, cluster_sizes

def extract_topic_keywords(df, cluster_labels, n_terms=10):
    """使用自定义c-TF-IDF提取主题关键词"""
    logger.info("正在使用自定义 c-TF-IDF 提取主题关键词...")
    df['cluster'] = cluster_labels
    df['text'] = df['Title'].fillna('') + ' ' + df['Abstract'].fillna('')
    
    cluster_texts = defaultdict(list)
    for text, cluster in zip(df['text'], df['cluster']):
        cluster_texts[cluster].append(text)
    
    merged_texts = [" ".join(texts) for texts in cluster_texts.values()]
    cluster_order = list(cluster_texts.keys())
    
    vectorizer = TfidfVectorizer(stop_words='english', min_df=2, max_df=0.8)
    tfidf_matrix = vectorizer.fit_transform(merged_texts)
    feature_names = vectorizer.get_feature_names_out()
    
    top_keywords = {}
    for idx, cluster_id in enumerate(cluster_order):
        row = tfidf_matrix[idx].toarray().flatten()
        top_indices = np.argsort(row)[-n_terms:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        top_keywords[cluster_id] = top_words
        logger.info(f"簇 {cluster_id} 关键词: {', '.join(top_words)}")
    
    return top_keywords, vectorizer, tfidf_matrix

# --- 核心标注函数 ---

def annotate_clusters(df, cluster_labels, top_keywords, api_keys, model_name, cache_path=None, cache_dir=None, n_max_annotate_words=8):
    """使用指定模型对所有簇进行标注，避免重复标签，重复最多重试3次"""

    # 缓存加载
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)
    else:
        cache = {}
        
    logger.info(f"正在使用 {model_name} 对所有簇进行标注...")

    # 确定模型提供商和API凭证
    provider = "deepseek" if "deepseek" in model_name else "qwen" if "qwen" in model_name else "hunyuan"
    api_func = call_deepseek_api if provider == "deepseek" else call_qwen_api if provider == "qwen" else call_hunyuan_sdk
    api_creds = api_keys['deepseek'] if provider == "deepseek" else api_keys['qwen'] if provider == "qwen" else api_keys['hunyuan']

    df['cluster'] = cluster_labels
    annotations = {}
    confidences = {}

    used_labels = set()  # 用于检测重复

    system_prompt = (
        """
        You are an expert in academic topic labeling.

Rules:
1. Output a concise 3–{n_max_annotate_words} word English topic label.
2. NO explanations.
3. The label MUST be DISTINCT from all previously generated labels:
   {used_labels}
4. If there is semantic overlap, produce an alternative phrasing
   that maintains meaning but avoids duplication.
5. Avoid producing the same phrase twice across retries.
"""
    )

    all_cluster_ids = list(sorted(set(cluster_labels)))

    for cluster_id in all_cluster_ids:
        key = f"{model_name}_cluster_{cluster_id}"

        # 从缓存加载
        if key in cache:
            content, confidence = cache[key]

            # 如果缓存内容重复，也要执行去重逻辑
            if content not in used_labels:
                used_labels.add(content)
                annotations[cluster_id] = content
                confidences[cluster_id] = confidence
                logger.info(f"簇 {cluster_id} 标注从缓存加载: {content} (置信度: {confidence:.2f})")
                continue
            else:
                logger.info(f"簇 {cluster_id} 缓存标注'{content}'重复，重新标注。")
        else:
            content = None

        # -------------------------
        # 生成提示词输入
        # -------------------------
        cluster_docs = df[df['cluster'] == cluster_id]
        sample_size = min(3, len(cluster_docs))
        samples = cluster_docs.sample(n=sample_size, random_state=42)

        keywords_str = ', '.join(top_keywords.get(cluster_id, []))
        abstracts_str = "\n".join([f"Abstract: {row['Abstract']}" for _, row in samples.iterrows()])
        titles_str = "\n".join([f"Title: {row['Title']}" for _, row in samples.iterrows()])

        user_prompt = f"""
System: {system_prompt}

### Input Data
System Instruction:
{system_prompt}

Titles:
{titles_str}

Keywords:
{keywords_str}

Sample Abstracts:
{abstracts_str}

### Metadata (ignore)
request_id: {uuid4()}
timestamp: {datetime.now().isoformat()}

### Output
Please generate a single topic label:

"""

        # -------------------------
        # 重试（避免重复标签）
        # -------------------------
        max_retries = 3
        final_label = None
        final_conf = 0.0

        for attempt in range(1, max_retries + 1):
            content, confidence = api_func(user_prompt, api_creds, model_name)

            if not content:
                logger.warning(f"簇 {cluster_id} 重试 {attempt}/{max_retries} 无响应，继续重试…")
                continue

            label_clean = content.strip()

            if label_clean not in used_labels:
                final_label = label_clean
                final_conf = confidence
                logger.info(f"簇 {cluster_id} 标注成功: {label_clean} (置信度: {confidence:.2f})")
                break
            else:
                logger.info(
                    f"簇 {cluster_id} 第 {attempt}/{max_retries} 次标注得到重复标签 '{label_clean}'，继续重试..."
                )

            time.sleep(1)

        # 重试失败 → fallback
        if final_label is None:
            fallback_label = f"Topic {cluster_id}"
            # 避免 fallback 再次冲突
            if fallback_label in used_labels:
                fallback_label = f"Topic {cluster_id} (alt)"
            final_label = fallback_label
            final_conf = 0.0
            logger.warning(f"簇 {cluster_id} 多次标注失败，使用 fallback 标签: {final_label}")

        # 保存结果
        used_labels.add(final_label)
        annotations[cluster_id] = final_label
        confidences[cluster_id] = final_conf
        cache[key] = (final_label, final_conf)

        time.sleep(1)

    # 保存缓存
    if cache_path:
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache, f, indent=4, ensure_ascii=False)
        logger.info("缓存保存完成。")

    return annotations, confidences


# --- 一致性计算和高级主题生成 ---

def calculate_consistency_and_merge(model1_ann, model1_conf, model2_ann, model2_conf, api_keys, cache_dir='cache'):
    """计算一致性并生成主题"""
    logger.info("正在计算标注一致性并生成主题...")
    # 大模型生成主题标准化映射
    llm_generated_mapping_cache_path = Path(cache_dir) / "llm_generated_mapping.json"
    if llm_generated_mapping_cache_path.exists():
        with open(llm_generated_mapping_cache_path, 'r', encoding='utf-8') as f:
            llm_generated_mapping = json.load(f)
        logger.info("从缓存加载大模型生成的映射字典...")
        json.dumps(llm_generated_mapping, indent=2, ensure_ascii=False)
    else:
        logger.info("调用大模型生成主题标准化映射...")
        all_unique_topics = set(model1_ann.values()).union(set(model2_ann.values()))

        prompt = f"""
        I have a list of topic labels that have semantic overlap or similarity. Please help me group them and provide a standardized, concise English topic name for each group.
        Please format your output as a JSON object where the keys are the standardized topic names and the values are lists of the original labels belonging to each topic.
        Here is my list of topics:
        {all_unique_topics}
        Please return only the JSON, without any additional explanation.
        """
        logger.info(f"提示词大小: {len(prompt)} 字符")
        logger.info("返回太多内容可能需要等待较长时间，请耐心等待...")
        
        cnt = 0
        while True:
            standardized_mapping_str, _ = call_deepseek_api(prompt, api_keys['deepseek'], model="deepseek-chat", logprobs=False, timeout=600)
            cnt += 1
            logger.info(f"尝试解析 LLM 生成的映射字典，尝试次数: {cnt}")
            logger.info(standardized_mapping_str)
            try:
                llm_generated_mapping = json.loads(standardized_mapping_str.replace("```json", "").replace("```", ""))
                
                with open(llm_generated_mapping_cache_path, 'w', encoding='utf-8') as f:
                    json.dump(llm_generated_mapping, f, indent=2, ensure_ascii=False)
                
                logger.info("大模型生成的映射字典:")
                logger.info(json.dumps(llm_generated_mapping, indent=2, ensure_ascii=False))
                break
            except json.JSONDecodeError:
                logger.info("API 返回的不是有效的 JSON 格式。")
                if cnt >=3:
                    logger.info("多次尝试后仍无法解析 JSON，跳过主题标准化步骤。")
                    llm_generated_mapping = {}
                    break
    if llm_generated_mapping != {}:
        final_topic_mapping = {}
        for standard_name, original_topics in llm_generated_mapping.items():
            for topic in original_topics:
                final_topic_mapping[topic] = standard_name

        # logger.info("\n最终可用的映射字典:")
        # logger.info(final_topic_mapping)
        llm_a_topics_std = [final_topic_mapping.get(topic, "other") for topic in model1_ann.values()]
        llm_b_topics_std = [final_topic_mapping.get(topic, "other") for topic in model2_ann.values()]

        # logger.info(f"\nLLM A 标准化后: {llm_a_topics_std}")
        # logger.info(f"LLM B 标准化后: {llm_b_topics_std}")

        # 将字符串类别转换为整数
        all_std_topics = list(set(llm_a_topics_std + llm_b_topics_std))
        topic_to_int = {topic: i for i, topic in enumerate(all_std_topics)}

        reliability_data = [
            [topic_to_int[t] for t in llm_a_topics_std],
            [topic_to_int[t] for t in llm_b_topics_std]
        ]

        # logger.info(f"\n用于计算的可靠性数据矩阵:\n{reliability_data}")

        # 计算 Krippendorff's Alpha
        alpha = krippendorff.alpha(reliability_data, level_of_measurement='nominal')
        logger.info(f"\n最终计算出的 Krippendorff's Alpha: {alpha:.4f}")
    else:
        logger.info("跳过 Krippendorff's Alpha 计算，直接使用原始标注。")
        llm_a_topics_std = list(model1_ann.values())
        llm_b_topics_std = list(model2_ann.values())
        reliability_data = [
            [model1_ann[cluster_id] for cluster_id in model1_ann],
            [model2_ann[cluster_id] for cluster_id in model2_ann]
        ]
        alpha = krippendorff.alpha(reliability_data, level_of_measurement='nominal')
        logger.info(f"\n计算出的 Krippendorff's Alpha: {alpha:.4f}")
        

    # 2. 生成主题
    high_level_topics = {}
    for cluster_id in model1_ann:
        if cluster_id in model2_ann:
            # 基于置信度选择更好的标注作为基础
            base_label = model1_ann[cluster_id] if model1_conf[cluster_id] > model2_conf[cluster_id] else model2_ann[cluster_id]
            high_level_topics[cluster_id] = base_label
        else:
            high_level_topics[cluster_id] = model1_ann[cluster_id]
            
    return alpha, high_level_topics
def summarize_into_high_level_topics_llm(
    topics,
    api_keys,
    model_name="deepseek-chat",
    n_high_level_topics=8,
    cache_dir=None,
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
):
    """
    新版本：
    Step 0: 先用 embedding + KMeans 聚类成 5 个中层主题
    Step 1: LLM 对 5 个中层主题进行高层总结
    Step 2: 输出 cluster_id → 高层主题
    """

    import numpy as np
    from sklearn.cluster import KMeans
    from sentence_transformers import SentenceTransformer
    from pathlib import Path
    import json

    # ------------------------------
    # 读取缓存
    # ------------------------------
    high_level_topic_cache_path = Path(cache_dir) / f"high_level_topic_{n_high_level_topics}.json"
    if high_level_topic_cache_path.exists():
        with open(high_level_topic_cache_path, "r", encoding="utf-8") as f:
            high_level_topics = json.load(f)
        logger.info("从缓存加载 LLM 高级主题归纳结果…")
    else:
        logger.info(f"开始处理 {len(topics)} 个主题：先聚类成 5 个中层主题…")

        # ------------------------------
        # Step 0: 使用 embedding 构造文本向量 → 聚成 5 类
        # ------------------------------
        topic_ids = sorted(list(map(int, topics.keys())))
        topic_texts = [topics[cid] for cid in topic_ids]

        model = SentenceTransformer(embedding_model)
        embeddings = model.encode(topic_texts, show_progress_bar=False)

        kmeans = KMeans(n_clusters=5, random_state=42)
        mid_labels = kmeans.fit_predict(embeddings)

        # 构造中层主题簇
        mid_level_clusters = {i: [] for i in range(5)}
        for cid, label in zip(topic_ids, mid_labels):
            mid_level_clusters[label].append(cid)

        logger.info("5 个中层主题聚类完成，开始 LLM 归纳…")

        # ------------------------------
        # Step 1: 使用 LLM 对这 5 个主题再归纳为 n_high_level_topics 类
        # ------------------------------
        provider = "deepseek" if "deepseek" in model_name else "qwen"
        api_func = call_deepseek_api if provider == "deepseek" else call_qwen_api
        api_creds = api_keys["deepseek"] if provider == "deepseek" else api_keys["qwen"]

        # 创建输入文本
        mid_level_descriptions = []
        for k, cid_list in mid_level_clusters.items():
            labels = [topics[cid] for cid in cid_list]
            summary_text = "\n".join([f"{cid}: {lbl}" for cid, lbl in zip(cid_list, labels)])
            mid_level_descriptions.append(f"Cluster {k}:\n{summary_text}")

        merged_text = "\n\n".join(mid_level_descriptions)

        final_prompt = f"""
You are a top expert in scientometrics and research taxonomy.

Below are 5 mid-level topic clusters produced by KMeans from the original {len(topics)} topics:

{merged_text}

TASK:
1. Merge all topics into EXACTLY {n_high_level_topics} high-level themes.
2. Each high-level theme MUST contain:
   - A short English name (2–5 words)
   - A list of original cluster_ids
3. ALL cluster_ids (0–{len(topic_ids)-1}) MUST appear exactly once.
4. Output valid JSON ONLY:
{{
   "ThemeNameA": [1, 5, 9, ...],
   "ThemeNameB": [...],
   ...
}}
No explanation.

Metadata (ignore)
request_id: {uuid4()}
timestamp: {datetime.now().isoformat()}
"""

        content, _ = api_func(final_prompt, api_creds, model_name, timeout=600)

        # JSON 修复
        try:
            high_level_topics = json.loads(content.replace("```json", "").replace("```", ""))
        except:
            repaired = content.strip().replace("'", "\"")
            high_level_topics = json.loads(repaired)

        # ------------------------------
        # Step 2: 自动补齐缺失 ID（Edge cases）
        # ------------------------------
        used_ids = set()
        for arr in high_level_topics.values():
            used_ids.update(arr)

        missing = set(topic_ids) - used_ids
        if missing:
            logger.warning(f"发现 {len(missing)} 个 cluster_id 未被分配，自动加入 Misc。")
            high_level_topics.setdefault("Miscellaneous", []).extend(list(missing))

        if "Miscellaneous" in high_level_topics:
            misc_ids = high_level_topics["Miscellaneous"]
            if misc_ids:
                logger.info(f"调用 LLM 重新分配 {len(misc_ids)} 个 Misc cluster_ids…")

                # 准备所有主题文本
                misc_items = [(cid, topics[cid]) for cid in misc_ids]

                # 构建 prompt，让模型将 Misc id 重新分配到已有主题
                dist_prompt = f"""
You previously summarized research topics into high-level themes.

Here are the high-level themes you created:
{json.dumps({k: v for k, v in high_level_topics.items() if k != "Miscellaneous"}, indent=2)}

The following cluster_ids were not assigned (Miscellaneous). 
Please assign each of them into the MOST suitable existing theme.

Each item:
- cid: cluster id
- text: original topic text

Unassigned (Misc):
{json.dumps(misc_items, indent=2)}

TASK:
Return JSON with the SAME high-level theme names as before.
Reassign all Misc items into one of the EXISTING themes.
Do not create new theme names.
Do not output explanation.

Format:
{{
"ThemeA": [..., ...],
"ThemeB": [...],
...
}}

Metadata (ignore)
request_id: {uuid4()}
timestamp: {datetime.now().isoformat()}
"""

                final_content, _ = api_func(dist_prompt, api_creds, model_name, timeout=600)

                try:
                    redistributed = json.loads(final_content.replace("```json", "").replace("```", ""))
                except:
                    redistributed = json.loads(final_content.replace("'", "\""))

                high_level_topics = redistributed
                logger.info("Misc 项目已成功重新分配。")

        # 保存缓存
        with open(high_level_topic_cache_path, "w", encoding="utf-8") as f:
            json.dump(high_level_topics, f, indent=2, ensure_ascii=False)

        

    # ------------------------------
    # Step 3: 返回 cluster_id → 高层主题
    # ------------------------------
    cluster_to_high = {}
    for theme, cid_list in high_level_topics.items():
        for cid in cid_list:
            cluster_to_high[int(cid)] = theme

    return cluster_to_high


# def summarize_into_high_level_topics_llm(topics, api_keys, model_name="deepseek-chat", n_high_level_topics=8, cache_dir=None):
#     """
#     使用 LLM 将 200 个主题归纳为 n_super_topics 个高级主题（LLM 聚类）。
#     输出：cluster_to_super（dict）
#     """
#     high_level_topic_cache_path = Path(cache_dir) / f"high_level_topic_{n_high_level_topics}.json"
#     if high_level_topic_cache_path.exists():
#         with open(high_level_topic_cache_path, 'r', encoding='utf-8') as f:
#             high_level_topics = json.load(f)
#         logger.info("从缓存加载大模型生成的高级主题...")
#         json.dumps(str(high_level_topic_cache_path), indent=2, ensure_ascii=False)
#     else:
#         logger.info(f"LLM 正在归纳 {len(topics)} 个主题为 {n_high_level_topics} 个高级主题…")

#         provider = "deepseek" if "deepseek" in model_name else "qwen"
#         api_func = call_deepseek_api if provider == "deepseek" else call_qwen_api
#         api_creds = api_keys['deepseek'] if provider == "deepseek" else api_keys['qwen']

#         topic_list = [f"{cid}: {label}" for cid, label in topics.items()]
#         topic_text = "\n".join(topic_list)

#         # ---- 更稳定的 prompt ----
#         user_prompt = f"""
#             You are an expert in scientometrics and research taxonomy construction.

#             Below is a list of fine-grained research topics (cluster_id: label):

#             {topic_text}

#             TASK:
#             1. Group the {len(topics)} topics into EXACTLY {n_high_level_topics} high level topics.
#             2. Each high topic MUST have:
#             - A short English name (2-5 words)
#             - A list of cluster_ids belonging to it
#             3. ALL cluster_ids MUST appear exactly once.
#             4. Output MUST be valid JSON. No explanation, no comments.

#             IMPORTANT: If a topic could fit into multiple categories, assign it to the MOST RELEVANT one.

#             Required JSON schema example:

#             {{
#             "Foundation Models": [0, 4, 12, ...],
#             "AI Safety & Alignment": [1, 7, 19, ...],
#             "Multimodal Models": [...],
#             ...
#             }}
#             """

#         content, _ = api_func(user_prompt, api_creds, model_name, timeout=600, logprobs=False)

#         # JSON 解析增强处理
#         try:
#             high_level_topics = json.loads(content.replace("```json", "").replace("```"))
#             with open(high_level_topic_cache_path, 'w', encoding='utf-8') as f:
#                 json.dump(high_level_topics, f, indent=2, ensure_ascii=False)
#         except:
#             repaired = content.strip().replace("'", "\"")
#             high_level_topics = json.loads(repaired)
#             with open(high_level_topic_cache_path, 'w', encoding='utf-8') as f:
#                 json.dump(high_level_topics, f, indent=2, ensure_ascii=False)

#     cluster_to_high_level = {}
#     for high_name, cid_list in high_level_topics.items():
#         for cid in cid_list:
#             cluster_to_high_level[int(cid)] = high_name

#     return cluster_to_high_level


# --- 主函数 ---
logger = setup_logging()
def main():
    
    logger.info("开始文献计量分析")
    api_keys, params = load_config()
    if params['data_dir'] is not None:
        file_path = os.path.join(params['data_dir'], params['filename'])
    else:
        logger.info("请在配置文件中指定 data_dir 参数。并确保数据文件存在。")
        return
    df = load_and_filter_data(file_path)
    cache_dir = Path('cache') if params.get('cache_dir') is None else Path(params['cache_dir'])
    if not cache_dir.exists():
        cache_dir.mkdir(parents=True)
    results_dir = Path('results') if params.get('results_dir') is None else Path(params['results_dir'])
    if not results_dir.exists():
        results_dir.mkdir(parents=True)
    
    sentence_embeddings_cache = cache_dir / "sentence_embeddings.npy"
    reduced_embeddings_cache = cache_dir / "reduced_embeddings.npy"
    if os.path.exists(sentence_embeddings_cache):
        logger.info("加载缓存的嵌入...")
        embeddings = np.load(sentence_embeddings_cache)
    else:
        embeddings = get_sentence_embeddings(df, params['model_name'])
        np.save(sentence_embeddings_cache, embeddings)
    
    if os.path.exists(reduced_embeddings_cache):
        logger.info("加载缓存的降维嵌入...")
        embeddings_reduced = np.load(reduced_embeddings_cache)
    else:
        embeddings_reduced, _ = reduce_dimensions(embeddings, params['n_components'], params['n_neighbors'], params['min_dist'])
        np.save(reduced_embeddings_cache, embeddings_reduced)

    if os.path.exists(cache_dir / "cluster_labels.npy"):
        logger.info("加载缓存的聚类标签...")
        cluster_labels = np.load(cache_dir / "cluster_labels.npy")
    else:
        cluster_labels, _ = cluster_documents(embeddings_reduced, params['n_clusters'])
        np.save(cache_dir / "cluster_labels.npy", cluster_labels)
    silhouette_avg, _ = evaluate_clustering(embeddings_reduced, cluster_labels)
    top_keywords, _, _ = extract_topic_keywords(df, cluster_labels, params['n_terms'])

    # 确定使用的模型
    model1_name = "deepseek-chat"
    model2_name = "qwen-turbo"
    # model2_name = "hunyuan-turbos-latest" # 假设两个API都可用

    # 进行标注
    # 进行标注
    model2_annotations, model2_confidences = annotate_clusters(
        df, 
        cluster_labels, 
        top_keywords, 
        api_keys, 
        model2_name, 
        cache_path=cache_dir / "model2_annotations_cache.json", 
        cache_dir=params['cache_dir'],
        n_max_annotate_words=params['n_max_annotate_words']
    )

    model1_annotations, model1_confidences = annotate_clusters(
        df, 
        cluster_labels, 
        top_keywords, 
        api_keys, 
        model1_name, 
        cache_path=cache_dir / "model1_annotations_cache.json", 
        cache_dir=params['cache_dir'],
        n_max_annotate_words=params['n_max_annotate_words']
    )
    # 计算一致性和生成主题
    alpha, topics = calculate_consistency_and_merge(
        model1_annotations, model1_confidences, 
        model2_annotations, model2_confidences,
        api_keys, cache_dir
    )

    # 保存结果
    df['cluster'] = cluster_labels
    df[f"{model1_name}_annotations"] = df['cluster'].map(model1_annotations)
    df[f"{model1_name}_confidences"] = df['cluster'].map(model1_confidences)
    df[f"{model2_name}_annotations"] = df['cluster'].map(model2_annotations)
    df[f"{model2_name}_confidences"] = df['cluster'].map(model2_confidences)
    df['topic'] = df['cluster'].map(topics)
    
    output_columns = ['ID', 
                      'Title', 
                      'Abstract', 
                      'cluster', 
                      f"{model1_name}_annotations", 
                      f"{model1_name}_confidences", 
                      f'{model2_name}_annotations',
                      f'{model2_name}_confidences']
    for col in df.columns:
        if col not in output_columns: output_columns.append(col)
    
    df.to_csv(results_dir / "LLM_bibliometric_clustered.csv", index=False, columns=output_columns)
    
    # def fix_keys(d):
    #     return {int(k) if isinstance(k, (np.integer,)) else k: v for k, v in d.items()}

    with open(results_dir / "cluster_results.json", "w", encoding="utf-8") as f:
        json.dump({
            'top_keywords': {str(k): v for k, v in top_keywords.items()},
            f"{model1_name}_annotations": {str(k): v for k, v in model1_annotations.items()},
            f"{model1_name}_confidences": {str(k): v for k, v in model1_confidences.items()},
            f"{model2_name}_annotations": {str(k): v for k, v in model2_annotations.items()},
            f"{model2_name}_confidences": {str(k): v for k, v in model2_confidences.items()},
            'topics': {str(k): v for k, v in topics.items()},
            'silhouette_avg': float(silhouette_avg),
            'krippendorff_alpha': float(alpha)
        }, f, ensure_ascii=False, indent=2)
    
    logger.info("分析完成，结果已保存")

    logger.info(f"开始使用模型 qwen-turbo 进行高级主题归纳...")
    
    cluster_to_high_lever_topics = summarize_into_high_level_topics_llm(topics, api_keys, "qwen-turbo", params['n_high_level_topics'], cache_dir=cache_dir)
    s = set()
    for k, v in cluster_to_high_lever_topics.items():
        s.add(k)
    print(f"覆盖的簇数量: {len(s)}")
    df['high_level_topic'] = df['cluster'].map(cluster_to_high_lever_topics)


    logger.info(f"高级主题: {df['high_level_topic'].unique()}")
    df.to_csv(results_dir / f"LLM_bibliometric_clustered_with_{params['n_high_level_topics']}_high_level_topics.csv", index=False, columns=output_columns + ['high_level_topic'])
    logger.info("高级主题归纳完成，结果已保存。")
    # 打印添加的列的说明
    logger.info("\n添加的列说明：")
    logger.info("- cluster: 文档所属的细粒度主题簇编号。")
    logger.info(f"- {model1_name}_annotations: 使用 {model1_name} 模型对簇进行的主题标注。")
    logger.info(f"- {model1_name}_confidences: {model1_name} 模型标注的置信度。")
    logger.info(f"- {model2_name}_annotations: 使用 {model2_name} 模型对簇进行的主题标注。")
    logger.info(f"- {model2_name}_confidences: {model2_name} 模型标注的置信度。")
    logger.info(f"- topics: 最终合并后的主题标签。(选择置信度更高的模型标注)")
    logger.info(f"- high_level_topic: 使用 qwen-turbo 模型归纳的高级主题标签。")

    logger.info(f"两个模型标注的一致性（Krippendorff's Alpha）: {alpha}")
if __name__ == "__main__":
    main()