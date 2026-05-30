import json
import os
import networkx as nx
import numpy as np
import math
import time

class Graph:
    def __init__(self, nodes, edges):
        self.N = len(nodes)
        self.nodes = nodes
        self.node_to_idx = {node: i for i, node in enumerate(nodes)}
        
        # Build adjacency matrix
        self.G_adj = np.zeros((self.N, self.N))
        for edge in edges:
            if edge[0] in self.node_to_idx and edge[1] in self.node_to_idx:
                i = self.node_to_idx[edge[0]]
                j = self.node_to_idx[edge[1]]
                self.G_adj[i][j] = 1
                self.G_adj[j][i] = 1
        
        # Compute node degrees
        self.node_degrees = np.sum(self.G_adj, axis=1).astype(int)
        self.max_degree = max(self.node_degrees) if self.N > 0 else 0
        self.node_attributes = None

class RepMethod:
    def __init__(self):
        self.max_layer = 2
        self.num_buckets = 2
        self.alpha = 0.5
        self.gammastruc = 1.0
        self.gammaattr = 1.0
        self.k = 10
        self.p = None
        self.normalize = True

# Input: graph, RepMethod
# Output: dictionary of dictionaries: for each node, dictionary containing {node : {layer_num : [list of neighbors]}}
def get_khop_neighbors(graph, rep_method):
    if rep_method.max_layer is None:
        rep_method.max_layer = graph.N

    kneighbors_dict = {}

    # only 0-hop neighbor of a node is itself
    for node in range(graph.N):
        neighbors = np.nonzero(graph.G_adj[node])[-1].tolist()
        if len(neighbors) == 0:  # disconnected node
            kneighbors_dict[node] = {0: set([node]), 1: set()}
        else:
            kneighbors_dict[node] = {0: set([node]), 1: set(neighbors) - set([node])}

    # For each node, keep track of neighbors we've already seen
    all_neighbors = {}
    for node in range(graph.N):
        all_neighbors[node] = set([node])
        all_neighbors[node] = all_neighbors[node].union(kneighbors_dict[node][1])

    # Recursively compute neighbors in k
    current_layer = 2
    while True:
        if rep_method.max_layer is not None and current_layer > rep_method.max_layer:
            break
        reached_max_layer = True

        for i in range(graph.N):
            # All neighbors k-1 hops away
            neighbors_prevhop = kneighbors_dict[i][current_layer - 1]

            khop_neighbors = set()
            # Add neighbors of each k-1 hop neighbors
            for n in neighbors_prevhop:
                neighbors_of_n = kneighbors_dict[n][1]
                for neighbor2nd in neighbors_of_n:
                    khop_neighbors.add(neighbor2nd)

            # Correction step: remove already seen nodes
            khop_neighbors = khop_neighbors - all_neighbors[i]

            # Add neighbors at this hop to set of nodes we've already seen
            num_nodes_seen_before = len(all_neighbors[i])
            all_neighbors[i] = all_neighbors[i].union(khop_neighbors)
            num_nodes_seen_after = len(all_neighbors[i])

            # See if we've added any more neighbors
            if len(khop_neighbors) > 0:
                reached_max_layer = False

            # add neighbors
            kneighbors_dict[i][current_layer] = khop_neighbors

        if reached_max_layer:
            break
        else:
            current_layer += 1
    return kneighbors_dict

# Turn lists of neighbors into a degree sequence
def get_degree_sequence(graph, rep_method, kneighbors, current_node):
    if rep_method.num_buckets is not None:
        degree_counts = [0] * int(math.log(graph.max_degree, rep_method.num_buckets) + 1)
    else:
        degree_counts = [0] * (graph.max_degree + 1)

    # For each node in k-hop neighbors, count its degree
    for kn in kneighbors:
        weight = 1  # unweighted graphs supported here
        degree = graph.node_degrees[kn]
        if rep_method.num_buckets is not None:
            try:
                degree_counts[int(math.log(degree, rep_method.num_buckets))] += weight
            except:
                pass
        else:
            degree_counts[degree] += weight
    return degree_counts

# Get structural features for nodes in a graph based on degree sequences of neighbors
def get_features(graph, rep_method, verbose=True):
    # Get k-hop neighbors of all nodes
    khop_neighbors_nobfs = get_khop_neighbors(graph, rep_method)

    graph.khop_neighbors = khop_neighbors_nobfs

    if verbose:
        print(f"max degree: {graph.max_degree}")

    G_adj = graph.G_adj
    num_nodes = G_adj.shape[0]
    if rep_method.num_buckets is None:
        num_features = graph.max_degree + 1
    else:
        num_features = int(math.log(graph.max_degree, rep_method.num_buckets)) + 1
    feature_matrix = np.zeros((num_nodes, num_features))

    for n in range(num_nodes):
        for layer in graph.khop_neighbors[n].keys():
            if len(graph.khop_neighbors[n][layer]) > 0:
                # degree sequence of node n at layer "layer"
                deg_seq = get_degree_sequence(graph, rep_method, graph.khop_neighbors[n][layer], n)
                # add degree info from this degree sequence, weighted depending on layer and discount factor alpha
                feature_matrix[n] += [(rep_method.alpha ** layer) * x for x in deg_seq]
    return feature_matrix

# Input: two vectors of the same length
# Output: number between 0 and 1 representing their similarity
def compute_similarity(graph, rep_method, vec1, vec2, node_attributes=None, node_indices=None):
    dist = rep_method.gammastruc * np.linalg.norm(vec1 - vec2)
    if graph.node_attributes is not None:
        # distance is number of disagreeing attributes
        attr_dist = np.sum(graph.node_attributes[node_indices[0]] != graph.node_attributes[node_indices[1]])
        dist += rep_method.gammaattr * attr_dist
    return np.exp(-dist)

# Sample landmark nodes (to compute all pairwise similarities to in Nystrom approx)
def get_sample_nodes(graph, rep_method, verbose=True):
    # Sample uniformly at random
    sample = np.random.permutation(np.arange(graph.N))[:rep_method.p]
    return sample

# Get dimensionality of learned representations
def get_feature_dimensionality(graph, rep_method, verbose=True):
    p = int(rep_method.k * math.log(graph.N, 2))
    if verbose:
        print(f"feature dimensionality is {min(p, graph.N)}")
    rep_method.p = min(p, graph.N)
    return rep_method.p

# xNetMF pipeline
def get_representations(graph, rep_method, verbose=True):
    # Node identity extraction
    feature_matrix = get_features(graph, rep_method, verbose)

    # Efficient similarity-based representation
    # Get landmark nodes
    if rep_method.p is None:
        rep_method.p = get_feature_dimensionality(graph, rep_method, verbose=verbose)
    elif rep_method.p > graph.N:
        print("Warning: dimensionality greater than number of nodes. Reducing to n")
        rep_method.p = graph.N
    landmarks = get_sample_nodes(graph, rep_method, verbose=verbose)

    # Explicitly compute similarities of all nodes to these landmarks
    C = np.zeros((graph.N, rep_method.p))
    for node_index in range(graph.N):
        for landmark_index in range(rep_method.p):
            # select the p-th landmark
            C[node_index, landmark_index] = compute_similarity(graph,
                                                               rep_method,
                                                               feature_matrix[node_index],
                                                               feature_matrix[landmarks[landmark_index]],
                                                               graph.node_attributes,
                                                               (node_index, landmarks[landmark_index]))

    # Compute Nystrom-based node embeddings
    try:
        W_pinv = np.linalg.pinv(C[landmarks])
        U, X, V = np.linalg.svd(W_pinv)
        Wfac = np.dot(U, np.diag(np.sqrt(X)))
        reprsn = np.dot(C, Wfac)
    except:
        # Fallback to random embeddings if SVD fails
        reprsn = np.random.randn(graph.N, rep_method.p)

    # Post-processing step to normalize embeddings
    if rep_method.normalize:
        norm = np.linalg.norm(reprsn, axis=1).reshape((reprsn.shape[0], 1))
        norm[norm == 0] = 1  # Avoid division by zero
        reprsn = reprsn / norm
        
    # Pad or truncate to fixed dimension 64 to ensure compatibility with downstream models
    target_dim = 64
    if reprsn.shape[1] < target_dim:
        reprsn = np.pad(reprsn, ((0, 0), (0, target_dim - reprsn.shape[1])), mode='constant')
    elif reprsn.shape[1] > target_dim:
        reprsn = reprsn[:, :target_dim]
        
    return reprsn

def load_structure_graph(graph_path):
    """Load structure graph from JSON file"""
    with open(graph_path, 'r', encoding='utf8') as f:
        data = json.load(f)
    
    # Extract nodes and edges
    nodes = []
    node_ids = set()
    edges = []
    
    # Add object nodes
    for obj in data.get('objects', []):
        obj_id = obj['id']
        if obj_id not in node_ids:
            nodes.append(obj_id)
            node_ids.add(obj_id)
    
    # Add relationship edges
    for rel in data.get('relationships', []):
        subject = rel['subject']
        obj = rel['object']
        if subject in node_ids and obj in node_ids:
            edges.append((subject, obj))
    
    return nodes, edges

def process_structure_graphs(graph_dir, output_dir):
    """Process all structure graphs in the directory"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    rep_method = RepMethod()
    
    for filename in os.listdir(graph_dir):
        if filename.endswith('.json'):
            graph_path = os.path.join(graph_dir, filename)
            output_path = os.path.join(output_dir, filename)
            
            try:
                # Load structure graph
                nodes, edges = load_structure_graph(graph_path)
                
                if not nodes:
                    print(f"Empty graph: {filename}")
                    continue
                
                # Create graph object
                graph = Graph(nodes, edges)
                
                # Extract structural embeddings
                embeddings = get_representations(graph, rep_method, verbose=False)
                
                # Save embeddings
                embedding_dict = {}
                for i, node in enumerate(nodes):
                    embedding_dict[node] = embeddings[i].tolist()
                
                with open(output_path, 'w', encoding='utf8') as f:
                    json.dump(embedding_dict, f, ensure_ascii=False, indent=2)
                
                print(f"Processed: {filename}")
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    graph_dir = '../img_struct_graph_v2'
    output_dir = 'structural_embeddings1'
    process_structure_graphs(graph_dir, output_dir)
