import spacy
import numpy as np
import networkx as nx
import json
import os
import math
import ast
import time
import tqdm
import multiprocessing
from structural_feature_extractor import RepMethod, Graph, get_representations

# 1. 建议先安装中型模型以获得词向量：python -m spacy download en_core_web_md
try:
    nlp = spacy.load("en_core_web_md") # 使用 md 模型获得更好的向量支持
except:
    print("正在下载 spacy md 模型...")
    os.system("python -m spacy download en_core_web_md")
    nlp = spacy.load("en_core_web_md")

class UnifiedGraphGenerator:
    def __init__(self, structural_dim=64, similarity_threshold=0.95):
        self.structural_dim = structural_dim
        self.similarity_threshold = similarity_threshold # 语义对齐阈值
        np.random.seed(42)

    def get_unified_embeddings(self, data_item, image_struct_json):
        tokens = data_item.get('token', data_item.get('tokens', []))
        text_len = len(tokens)

        # --- 步骤 1 & 2 与原版一致 (构建文本图和图像节点) ---
        doc = nlp(" ".join(tokens)) # 重新处理以获取完整的向量上下文
        
        G = nx.Graph()
        # 原有的节点添加逻辑 (从V2搬运并适配新doc)
        for i, token in enumerate(doc):
            if i >= text_len: break # 防止 join/split 导致 token 数量不一致的越界
            G.add_node(i, label=token.text.lower(), type='text')
            if token.head.i < len(doc) and token.head.i != i:
                G.add_edge(i, token.head.i)

        # 2. 添加图像节点与结构
        img_nodes = image_struct_json.get('objects', [])
        node_id_map = {}
        for i, obj in enumerate(img_nodes):
            global_idx = text_len + i
            node_id_map[obj['id']] = global_idx
            G.add_node(global_idx, label=obj.get('label', obj['id']).lower(), type='image')

        for rel in image_struct_json.get('relationships', []):
            u = node_id_map.get(rel['subject'])
            v = node_id_map.get(rel['object'])
            if u is not None and v is not None:
                G.add_edge(u, v)

        # 3. 跨模态语义对齐 (改进点)
        # 预先处理图像标签的 NLP 对象，避免在循环中重复调用
        img_docs = [nlp(obj.get('label', '').lower()) for obj in img_nodes]

        for t_idx in range(min(text_len, len(doc))):
            token_nlp = doc[t_idx]
            
            for i, img_doc in enumerate(img_docs):
                i_idx = text_len + i
                
                # A. 字符串匹配（V2 原有逻辑，对所有词生效，包括停用词和标点）
                is_matched = False
                if token_nlp.text.lower() in img_doc.text or img_doc.text in token_nlp.text.lower():
                    G.add_edge(t_idx, i_idx, weight=1.0)
                    is_matched = True
                
                # B. 语义相似度匹配（V3 改进点，仅对非停用词/标点生效）
                if not is_matched and not (token_nlp.is_stop or token_nlp.is_punct):
                    if token_nlp.has_vector and img_doc.has_vector:
                        sim = token_nlp.similarity(img_doc)
                        if sim > self.similarity_threshold:
                            G.add_edge(t_idx, i_idx, weight=sim) # 相似度越高，结构关联越紧密

        # --- 步骤 4 & 5 与原版一致 (调用算法提取特征) ---
        adj = nx.to_numpy_array(G)
        nodes_list = list(G.nodes())

        rep_method = RepMethod()
        rep_method.p = self.structural_dim

        my_graph = Graph(nodes_list, [])
        my_graph.G_adj = adj
        my_graph.node_degrees = np.sum(adj, axis=1).astype(int)
        my_graph.max_degree = int(max(my_graph.node_degrees)) if len(my_graph.node_degrees) > 0 else 0

        embeddings = get_representations(my_graph, rep_method, verbose=False)

        # 5. 组装结果
        result = {}
        for i, n_idx in enumerate(nodes_list):
            node_data = G.nodes[n_idx]
            key = node_data['label']
            if node_data['type'] == 'image':
                key = f"{key}_{n_idx}" # 图像节点加后缀防止重复
            result[key] = embeddings[i].tolist()

        return result

# 全局生成器，用于 worker 进程
global_generator = None

def worker_init():
    global global_generator
    global_generator = UnifiedGraphGenerator(structural_dim=64)

def process_single_task(task):
    data_item, struct_json_path, img_id, save_path = task
    start_time = time.time()
    try:
        with open(struct_json_path, 'r', encoding='utf-8') as fs:
            image_struct_json = json.load(fs)
            if isinstance(image_struct_json, str):
                image_struct_json = json.loads(image_struct_json)
        
        embeddings = global_generator.get_unified_embeddings(data_item, image_struct_json)
        
        with open(save_path, 'w', encoding='utf-8') as fo:
            json.dump(embeddings, fo)
        
        cost_time = (time.time() - start_time) * 1000
        return f"SUCCESS:{img_id} (耗时: {cost_time:.1f}ms, 节点特征维数: {len(embeddings)})"
    except Exception as e:
        return f"ERROR:{img_id}:{str(e)}"

def batch_process():
    # 配置路径
    dataset_dir = './mre/doc'
    struct_graph_dir = './mre/img_struct_graph_mre_test'
    output_dir = './structural_embeddingsV3_mre'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 检查路径
    if not os.path.exists(dataset_dir):
        print(f"致命错误: 找不到数据集目录 {dataset_dir}")
        return
    if not os.path.exists(struct_graph_dir):
        print(f"致命错误: 找不到图像结构图目录 {struct_graph_dir}")
        return

    # 获取所有的txt文件
    txt_files = sorted([f for f in os.listdir(dataset_dir) if f.endswith('.txt')])

    print("正在收集任务...")
    tasks = []
    for txt_file in txt_files:
        file_path = os.path.join(dataset_dir, txt_file)
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data_item = ast.literal_eval(line.strip())
                    img_names = data_item.get('images', [])
                    # MRE dataset sometimes doesn't have an 'images' field but just 'img_id'
                    if 'img_id' in data_item:
                        img_names.append(data_item['img_id'])
                    for img_name in img_names:
                        img_id = os.path.splitext(img_name)[0]
                        save_path = os.path.join(output_dir, f"{img_id}.json")
                        
                        if os.path.exists(save_path):
                            continue
                        
                        struct_json_path = os.path.join(struct_graph_dir, f"{img_id}.json")
                        if os.path.exists(struct_json_path):
                            tasks.append((data_item, struct_json_path, img_id, save_path))
                except Exception as e:
                    print(f"读取行时出错: {e}")

    total_tasks = len(tasks)
    if total_tasks == 0:
        print("没有新任务需要处理（所有文件已存在）。")
        return

    print(f"总计新任务数: {total_tasks}，开启 12 个进程并行处理...")

    # 使用进程池处理
    with multiprocessing.Pool(processes=12, initializer=worker_init) as pool:
        # 使用 imap_unordered 并结合 tqdm 显示进度
        results = pool.imap_unordered(process_single_task, tasks)
        
        pbar = tqdm.tqdm(results, total=total_tasks, desc="并行处理进度")
        for res in pbar:
            if isinstance(res, str):
                if res.startswith("ERROR"):
                    tqdm.tqdm.write(f"\n{res}")
                elif res.startswith("SUCCESS"):
                    tqdm.tqdm.write(res)

if __name__ == "__main__":
    batch_process()
