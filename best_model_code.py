from transformers import BertModel, ViTModel
import torch
import torch.nn as nn
import math
import json
import os
import re


class FocalLoss(nn.Module):
    """Focal Loss: reduces weight of easy samples, focuses on hard/rare ones.
    
    Args:
        gamma (float): focusing parameter. Higher gamma = more focus on hard samples.
                       Common values: 0 (equivalent to CE), 1, 2 (recommended), 5.
    """
    def __init__(self, gamma=2):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction='none')

    def forward(self, logits, target):
        ce_loss = self.ce(logits, target)
        pt = torch.exp(-ce_loss)          # p_t: prob of the correct class
        loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        return loss


class RA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_attention_heads = 12
        self.hidden_size = 768
        self.attention_head_size = int(self.hidden_size / self.num_attention_heads)

        self.query = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.key = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.value = torch.nn.Linear(self.hidden_size, self.hidden_size)
        
        self.text_projection = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.image_projection = torch.nn.Linear(self.hidden_size, self.hidden_size)
        
        self.w_1 = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.w_2 = torch.nn.Linear(self.hidden_size, 1)
        
        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()


    # (bsz, seq_len, hidden_size) -> (bsz, num_heads, seq_len, head_size)
    def transpose_for_scores(self, x:torch.Tensor):
        # (bsz, seq_len, hidden_size) -> (bsz, seq_len, num_heads, head_size)
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.reshape(*new_x_shape)
        # (bsz, seq_len, num_heads, head_size) -> (bsz, num_heads, seq_len, head_size)
        return x.permute(0,2,1,3)
    
    def forward(self, text, image):
        bsz = text.shape[0]
        text_len = text.shape[1]
        image_len = image.shape[1]
        # (bsz, text_len, dim)
        text_emb = self.text_projection(text)
        # (bsz, img_len, dim)
        image_emb = self.image_projection(image)
        # (bsz, text_len, dim) -> (bsz, text_len, 1, dim)
        text_emb = text_emb.unsqueeze(2)
        # (bsz, img_len, dim) -> (bsz, 1, img_len, dim)
        image_emb = image_emb.unsqueeze(1)
        # (bsz, text_len, img_len, dim) 
        relavance = torch.mul(text_emb, image_emb)
        # (bsz, text_len, img_len, dim) 
        relavance = self.relu(self.w_1(relavance))
        # (bsz, 1, text_len ,img_len)
        relavance = self.sigmoid(self.w_2(relavance)).reshape(bsz, 1, text_len, image_len)
        
        mixed_query_layer = self.query(text)
        mixed_key_layer = self.key(image)
        mixed_value_layer = self.value(image)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # (bsz, num_heads, seq_len1, head_size) * (bsz, num_heads, head_size, seq_len2)
        # -> (bsz, num_heads, seq_len1, seq_len2)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1,-2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        

        attention_probs = torch.nn.Softmax(dim=-1)(attention_scores)
        attention_probs = attention_probs * (1 + relavance)
        attention_probs = attention_probs / (attention_probs.sum(-1, keepdim=True) + 1e-8)

        # (bsz, num_heads, seq_len1, seq_len2) * (bsz, num_heads, seq_len2, head_size)
        # (bsz, num_heads, seq_len1, head_size)
        context_layer = torch.matmul(attention_probs, value_layer)
        # (bsz, num_heads, seq_len1, head_size) -> (bsz, seq_len1, num_heads, head_size)
        context_layer = context_layer.permute(0,2,1,3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.hidden_size,)
        # (bsz, seq_len1, num_heads, head_size) -> (bsz, seq_len1, hidden_size)
        context_layer = context_layer.reshape(*new_context_layer_shape)
        return context_layer

class FusionLayer(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Concatenation-based fusion
        self.concat_proj = torch.nn.Linear(hidden_size * 2, hidden_size)
        
        # Attention-based fusion
        self.attention = torch.nn.Linear(hidden_size * 2, 1)
        self.softmax = torch.nn.Softmax(dim=1)
        
        # Gated fusion
        self.gate = torch.nn.Linear(hidden_size * 2, hidden_size)
        self.sigmoid = torch.nn.Sigmoid()

        self.layer_norm = nn.LayerNorm(hidden_size)
        
        self.relu = torch.nn.ReLU()
    
    def forward(self, semantic_emb, structural_emb, fusion_type='gated'):
        if fusion_type == 'concatenation':
            # Concatenation approach
            fused = torch.cat([semantic_emb, structural_emb], dim=-1)
            fused = self.relu(self.concat_proj(fused))
        elif fusion_type == 'attention':
            # Attention-based fusion
            combined = torch.stack([semantic_emb, structural_emb], dim=1)
            weights = self.attention(combined).squeeze(-1)
            weights = self.softmax(weights)
            fused = torch.sum(combined * weights.unsqueeze(-1), dim=1)
        elif fusion_type == 'gated':
            # Gated fusion
            gate = self.sigmoid(self.gate(torch.cat([semantic_emb, structural_emb], dim=-1)))
            fused = gate * semantic_emb + (1 - gate) * structural_emb
            fused = self.layer_norm(fused + semantic_emb)
        elif fusion_type == 'addition':
            # Element-wise addition
            fused = semantic_emb + structural_emb
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
        return fused


class KGAttentionFusion(nn.Module):
    """
    KG-aware attention fusion.
    KG acts as semantic memory for entity representations.
    """

    def __init__(self, hidden_size):
        super().__init__()

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

        self.softmax = nn.Softmax(dim=-1)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, semantic_emb, kg_emb):
        """
        semantic_emb: (bsz, hidden)
        kg_emb: (bsz, hidden)
        """

        q = self.query(semantic_emb)
        k = self.key(kg_emb)
        v = self.value(kg_emb)

        attn_score = torch.matmul(q.unsqueeze(1), k.unsqueeze(-1)).squeeze(-1)
        attn_score = attn_score / math.sqrt(q.size(-1))
        attn_weight = self.softmax(attn_score)

        kg_context = attn_weight * v

        output = semantic_emb + kg_context

        return self.layer_norm(output)

class KGGatedFusion(nn.Module):
    """
    KG-aware gated fusion.
    Uses a learnable gate to control the information flow between semantic embedding and KG embedding.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.gate = nn.Linear(hidden_size * 2, hidden_size)
        self.sigmoid = nn.Sigmoid()
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, semantic_emb, kg_emb):
        """
        semantic_emb: (bsz, hidden)
        kg_emb: (bsz, hidden)
        """
        # Calculate gate value based on both embeddings
        gate = self.sigmoid(self.gate(torch.cat([semantic_emb, kg_emb], dim=-1)))
        
        # Gated fusion: gate controls how much to keep from semantic vs KG
        # You can also use: fused = semantic_emb + gate * kg_emb if preferred
        fused = gate * semantic_emb + (1 - gate) * kg_emb
        
        return self.layer_norm(fused)

# Global-Local Relevance-Modulated Attention Network with Structural Information (GLRAMNet-S)
class GLRAWithStructure(torch.nn.Module):
    def __init__(self, num_labels, tokenizer, args, structural_embedding_dim=64):
        super().__init__()
        self.args = args
        self.bert = BertModel.from_pretrained(args.text_model_name)
        self.bert.resize_token_embeddings(len(tokenizer))
        self.vit = ViTModel.from_pretrained(args.image_model_name)
        self.vit.eval()
        self.vit_config = self.vit.config
        self.num_labels = num_labels
        self.dropout = torch.nn.Dropout(0.3)
        self.fc1 = torch.nn.Linear(self.vit_config.hidden_size, 768)
        self.ra = RA()
        self.fusion = FusionLayer(768)
        self.structural_proj = torch.nn.Linear(structural_embedding_dim, 768)
        self.fc = nn.Sequential(
            nn.Linear(768*6, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, num_labels)
        )
        self.head_start = tokenizer.convert_tokens_to_ids("<h>")
        self.tail_start = tokenizer.convert_tokens_to_ids("<t>")
        self.tokenizer = tokenizer
        self.structural_embedding_dim = structural_embedding_dim

        # added for KG
        self.kg_dim = args.kg_embedding_dim if hasattr(args, "kg_embedding_dim") else 300
        self.kg_proj = nn.Linear(self.kg_dim, 768)
        self.kg_norm = nn.LayerNorm(768)
        self.kg_fusion = KGGatedFusion(768)

    
    def load_structural_embeddings(self, structural_emb_path):
        """Load structural embeddings from file"""
        with open(structural_emb_path, 'r', encoding='utf8') as f:
            return json.load(f)
    
    def _is_image_node(self, key: str) -> bool:
        """V2 image nodes follow 'label_idx' convention (e.g. 'person_15').
        Text nodes are plain lowercase tokens (e.g. 'man', 'the').
        """
        return bool(re.match(r'^.+_\d+$', key))

    def get_structural_embeddings(self, image_ids, structural_emb_dir, head_names, tail_names):
        """Get structural embeddings separated by node type (V2 unified graph).

        Returns:
            img_global_emb  : mean over image-object nodes  -> fused with ViT image repr
            text_global_emb : mean over text-token nodes    -> fused with [CLS] text repr
            head_emb        : structural emb for head entity (text node preferred)
            tail_emb        : structural emb for tail entity (text node preferred)
        """
        img_global_embeddings  = []
        text_global_embeddings = []
        head_embeddings = []
        tail_embeddings = []

        for img_id, h_name, t_name in zip(image_ids, head_names, tail_names):
            emb_path = os.path.join(structural_emb_dir, f"{img_id}.json")
            img_avg_emb  = None
            text_avg_emb = None
            h_emb = None
            t_emb = None

            if os.path.exists(emb_path):
                emb_dict = self.load_structural_embeddings(emb_path)
                if emb_dict:
                    # ── Separate image-object nodes from text-token nodes ──
                    img_embs  = {k: v for k, v in emb_dict.items() if     self._is_image_node(k)}
                    text_embs = {k: v for k, v in emb_dict.items() if not self._is_image_node(k)}

                    # Fix 1: global image embedding - image objects only (no text noise)
                    if img_embs:
                        img_avg_emb = torch.tensor(
                            list(img_embs.values()), dtype=torch.float32).mean(dim=0)

                    # Fix 2: global text embedding - text tokens only (V2 new signal)
                    if text_embs:
                        text_avg_emb = torch.tensor(
                            list(text_embs.values()), dtype=torch.float32).mean(dim=0)

                    # Fix 3: entity matching - text node first, image node as fallback
                    h_tokens = h_name.lower().split()
                    t_tokens = t_name.lower().split()

                    # Pass 1: exact token match in text nodes
                    for key, emb_val in text_embs.items():
                        key_lower = key.lower()
                        if any(tok == key_lower for tok in h_tokens) and h_emb is None:
                            h_emb = torch.tensor(emb_val, dtype=torch.float32)
                        if any(tok == key_lower for tok in t_tokens) and t_emb is None:
                            t_emb = torch.tensor(emb_val, dtype=torch.float32)

                    # Pass 2: substring match in image nodes (fallback)
                    if h_emb is None or t_emb is None:
                        for key, emb_val in img_embs.items():
                            base = key.lower().rsplit('_', 1)[0]  # strip _idx suffix
                            if h_name.lower() in base and h_emb is None:
                                h_emb = torch.tensor(emb_val, dtype=torch.float32)
                            if t_name.lower() in base and t_emb is None:
                                t_emb = torch.tensor(emb_val, dtype=torch.float32)

            # Fallbacks to zeros
            if img_avg_emb  is None: img_avg_emb  = torch.zeros(self.structural_embedding_dim)
            if text_avg_emb is None: text_avg_emb = torch.zeros(self.structural_embedding_dim)
            if h_emb is None: h_emb = torch.zeros(self.structural_embedding_dim)
            if t_emb is None: t_emb = torch.zeros(self.structural_embedding_dim)

            img_global_embeddings.append(img_avg_emb)
            text_global_embeddings.append(text_avg_emb)
            head_embeddings.append(h_emb)
            tail_embeddings.append(t_emb)

        device = self.bert.device
        return (
            torch.stack(img_global_embeddings).to(device),
            torch.stack(text_global_embeddings).to(device),
            torch.stack(head_embeddings).to(device),
            torch.stack(tail_embeddings).to(device),
        )

    def get_kg_embeddings(self, head_names, tail_names, kg_dict):
        """Get KG embeddings search by entity names from dictionary"""
        head_embs = []
        tail_embs = []

        for h, t in zip(head_names, tail_names):
            h_emb = kg_dict.get(h.lower(), None)
            t_emb = kg_dict.get(t.lower(), None)

            if h_emb is None:
                h_emb = torch.zeros(self.kg_dim)

            if t_emb is None:
                t_emb = torch.zeros(self.kg_dim)

            head_embs.append(torch.tensor(h_emb, dtype=torch.float32))
            tail_embs.append(torch.tensor(t_emb, dtype=torch.float32))

        device = self.bert.device

        return (
            torch.stack(head_embs).to(device),
            torch.stack(tail_embs).to(device),
        )

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, 
                main_images=None, aux_images=None, labels=None, 
                image_ids=None, head_names=None, tail_names=None, 
                structural_emb_dir=None, kg_dict=None):
        # (bsz, 4, 3, 224, 224) + (bsz, 12, 3, 224, 224) -> (bsz, 16, 3, 224, 224)
        pixel_values = torch.cat([main_images, aux_images], dim=1)
        bsz, img_len, channels, height, width = pixel_values.shape
        # (bsz, 16, 3, 224, 224) -> (bsz*16, 3, 224, 224)
        pixel_values = pixel_values.reshape(bsz*img_len, channels, height, width)
        with torch.no_grad():
            img_features = self.vit(pixel_values=pixel_values)[1]
        # (bsz*16, 768) -> (bsz, 16, 768)
        img_features = img_features.reshape(bsz, img_len, -1)
        img_features = self.fc1(img_features)
        # (bsz, 16, 768) -> (bsz, 4, 768)
        global_image_representation = img_features[:,0:4,:]
        # (bsz, 16, 768) -> (bsz, 12, 768)
        local_image_representation = img_features[:, 4:,:]

        # Load and process structural embeddings if provided (V2: img/text separated)
        structural_img_global_emb  = None
        structural_text_global_emb = None
        structural_head_emb = None
        structural_tail_emb = None
        if image_ids is not None and structural_emb_dir is not None and head_names is not None:
            # Returns: img_global, text_global, head, tail
            s_img_global, s_text_global, s_head, s_tail = self.get_structural_embeddings(
                image_ids, structural_emb_dir, head_names, tail_names)

            # Project all to 768-dim semantic space
            structural_img_global_emb  = self.structural_proj(s_img_global)
            structural_text_global_emb = self.structural_proj(s_text_global)
            structural_head_emb = self.structural_proj(s_head)
            structural_tail_emb = self.structural_proj(s_tail)

            # Expand image global to match (bsz, 4, 768) image representation shape
            structural_img_global_emb = structural_img_global_emb.unsqueeze(1).repeat(1, 4, 1)

        bert_output = self.bert(input_ids=input_ids,
                                attention_mask=attention_mask,
                                token_type_ids=token_type_ids)
        # (bsz, seq) -> (bsz, seq) -> [row(0-bsz), column(0-seq)]
        head_indexs = torch.eq(input_ids, self.head_start).nonzero(as_tuple=True)
        # bsz
        head_rows = head_indexs[0]
        # bsz
        head_columns = head_indexs[1]
        tail_indexs = torch.eq(input_ids, self.tail_start).nonzero(as_tuple=True)
        # bsz
        tail_rows = tail_indexs[0]
        # bsz
        tail_columns = tail_indexs[1]

        sequence_output = bert_output[0]  # bsz, len, hidden
        # (bsz, 1, hidden_size)
        global_text_representation = sequence_output[:,0:1,:]
        # (bsz, seq, hidden) -> (bsz, hidden)
        head_entity_output = sequence_output[head_rows,head_columns,:]
        tail_entity_output = sequence_output[tail_rows,tail_columns,:]

        # KG fusion
        if kg_dict is not None:
            h_kg_raw, t_kg_raw = self.get_kg_embeddings(head_names, tail_names, kg_dict)
            h_kg = self.kg_proj(h_kg_raw)
            t_kg = self.kg_proj(t_kg_raw)

            # normalize KG embedding (important for training stability)
            h_kg = self.kg_norm(h_kg)
            t_kg = self.kg_norm(t_kg)

            head_entity_output = self.kg_fusion(head_entity_output, h_kg)
            tail_entity_output = self.kg_fusion(tail_entity_output, t_kg)
        # Fusion of semantic and structural embeddings (V2: 4 structural signals)
        if structural_img_global_emb is not None:
            # Image global: structural graph of image objects fused with ViT image repr
            fused_global_image = self.fusion(global_image_representation, structural_img_global_emb)

            # Text global: [CLS] fused with unified text structural embedding (V2 new)
            struct_text_seq = structural_text_global_emb.unsqueeze(1)  # (bsz, 1, 768)
            fused_global_text = self.fusion(global_text_representation, struct_text_seq)

            # Entity-specific: text-node structural emb fused with BERT entity repr
            fused_head_text = self.fusion(head_entity_output, structural_head_emb)
            fused_tail_text = self.fusion(tail_entity_output, structural_tail_emb)
            local_text_representation = torch.stack([fused_head_text, fused_tail_text], dim=1)
            fused_local_image = local_image_representation
        else:
            fused_global_text = global_text_representation
            local_text_representation = torch.stack([head_entity_output, tail_entity_output], dim=1)
            fused_global_image = global_image_representation
            fused_local_image = local_image_representation

        # (bsz, 1, hidden)
        global_multimodal_representation = self.ra(fused_global_text, fused_global_image)
        # (bsz, 2, hidden)
        local_multimodal_representation = self.ra(local_text_representation, fused_local_image)
        # (bsz, 1, hidden) + (bsz, 2, hidden) + (bsz, 1, hidden) + (bsz, 2, hidden) -> (bsz, 6*hidden)
        final_representation = torch.cat([fused_global_text,
                                          local_text_representation,
                                          global_multimodal_representation,
                                          local_multimodal_representation], dim=1).reshape(bsz, -1)
        
        final_representation = self.dropout(final_representation)
        logits = self.fc(final_representation)
        loss = None
        
        loss_fct = FocalLoss(gamma=3)
        loss = loss_fct(logits, labels.view(-1))
        
        return loss, logits, labels
    
