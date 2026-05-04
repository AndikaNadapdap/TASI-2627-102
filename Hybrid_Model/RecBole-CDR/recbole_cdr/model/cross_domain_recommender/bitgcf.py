# -*- coding: utf-8 -*-
# @Time   : 2022/3/23
# @Author : Gaowei Zhang
# @Email  : 1462034631@qq.com

r"""
BiTGCF
################################################
Reference:
    Meng Liu et al. "Cross Domain Recommendation via Bi-directional Transfer Graph Collaborative Filtering Networks." in CIKM 2020.
"""

import numpy as np
import scipy.sparse as sp
import os
from logging import getLogger

import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from recbole_cdr.model.crossdomain_recommender import CrossDomainRecommender
from recbole.model.init import xavier_normal_initialization
from recbole.model.loss import EmbLoss
from recbole.utils import InputType


class BiTGCF(CrossDomainRecommender):
    r"""BiTGCF uses feature propagation and feature transfer to achieve bidirectional
        knowledge transfer between the two domains.
        We extend the basic BiTGCF model in a symmetrical way to support those datasets that have overlapped items.

    """
    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        super(BiTGCF, self).__init__(config, dataset)
        torch.set_default_dtype(torch.float32)

        # load dataset info
        self.SOURCE_LABEL = dataset.source_domain_dataset.label_field
        self.TARGET_LABEL = dataset.target_domain_dataset.label_field

        # load parameters info
        self.device = config['device']

        # load parameters info
        self.latent_dim = config['embedding_size']  # int type:the embedding size of lightGCN
        self.n_layers = config['n_layers']  # int type:the layer num of lightGCN
        self.reg_weight = config['reg_weight']  # float32 type: the weight decay for l2 normalization
        self.domain_lambda_source = config['lambda_source']  # float32 type: the weight of source embedding in transfer function
        self.domain_lambda_target = config['lambda_target']  # float32 type: the weight of target embedding in transfer function
        self.drop_rate = config['drop_rate']  # float32 type: the dropout rate
        self.connect_way = config['connect_way']  # str type: the connect way for all layers

        # define layers and loss
        self.source_user_embedding = torch.nn.Embedding(num_embeddings=self.total_num_users, embedding_dim=self.latent_dim)
        self.target_user_embedding = torch.nn.Embedding(num_embeddings=self.total_num_users, embedding_dim=self.latent_dim)

        self.source_item_embedding = torch.nn.Embedding(num_embeddings=self.total_num_items, embedding_dim=self.latent_dim)
        self.target_item_embedding = torch.nn.Embedding(num_embeddings=self.total_num_items, embedding_dim=self.latent_dim)

        with torch.no_grad():
            self.source_user_embedding.weight[self.overlapped_num_users: self.target_num_users].fill_(0)
            self.source_item_embedding.weight[self.overlapped_num_items: self.target_num_items].fill_(0)

            self.target_user_embedding.weight[self.target_num_users:].fill_(0)
            self.target_item_embedding.weight[self.target_num_items:].fill_(0)

        self.dropout = nn.Dropout(p=self.drop_rate)
        self.loss = nn.BCEWithLogitsLoss()
        self.reg_loss = EmbLoss()
        self.logger = getLogger()
        # self.kg_reg_weight = config['kg_reg_weight'] if 'kg_reg_weight' in config else 0.05
        # self.kg_batch_size = config['kg_batch_size'] if 'kg_batch_size' in config else 2048
        # self.kg_tail_min_freq = config['kg_tail_min_freq'] if 'kg_tail_min_freq' in config else 2
        # self.kg_tail_max_freq = config['kg_tail_max_freq'] if 'kg_tail_max_freq' in config else 20
        # self.kg_topk_per_item = config['kg_topk_per_item'] if 'kg_topk_per_item' in config else 20
        # self.kg_direct_pair_weight = config['kg_direct_pair_weight'] if 'kg_direct_pair_weight' in config else 1.5
        # self.kg_attr_pair_weight = config['kg_attr_pair_weight'] if 'kg_attr_pair_weight' in config else 1.0
        
        self.kg_reg_weight = config['kg_reg_weight']
        self.kg_batch_size = config['kg_batch_size']
        self.kg_tail_min_freq = config['kg_tail_min_freq']
        self.kg_tail_max_freq = config['kg_tail_max_freq']
        self.kg_topk_per_item = config['kg_topk_per_item']
        self.kg_direct_pair_weight = config['kg_direct_pair_weight']
        self.kg_attr_pair_weight = config['kg_attr_pair_weight']

        # generate intermediate data
        self.source_interaction_matrix = dataset.inter_matrix(form='coo', value_field=None, domain='source').astype(np.float32)
        self.target_interaction_matrix = dataset.inter_matrix(form='coo', value_field=None, domain='target').astype(np.float32)
        self.source_norm_adj_matrix = self.get_norm_adj_mat(
            self.source_interaction_matrix,
            self.total_num_users,
            self.total_num_items
        ).to(self.device).float().coalesce()
        
        self.target_norm_adj_matrix = self.get_norm_adj_mat(
            self.target_interaction_matrix,
            self.total_num_users,
            self.total_num_items
        ).to(self.device).float().coalesce()

        self.source_user_degree_count = torch.from_numpy(self.source_interaction_matrix.sum(axis=1)).to(self.device)
        self.target_user_degree_count = torch.from_numpy(self.target_interaction_matrix.sum(axis=1)).to(self.device)
        self.source_item_degree_count = torch.from_numpy(self.source_interaction_matrix.sum(axis=0)).transpose(0, 1).to(self.device)
        self.target_item_degree_count = torch.from_numpy(self.target_interaction_matrix.sum(axis=0)).transpose(0, 1).to(self.device)

        source_item_token2id = dataset.source_domain_dataset.field2token_id.get(self.SOURCE_ITEM_ID, {})
        target_item_token2id = dataset.target_domain_dataset.field2token_id.get(self.TARGET_ITEM_ID, {})
        self.source_kg_head_idx, self.source_kg_tail_idx, self.source_kg_pair_weight = self._build_kg_item_pairs(
            config['source_domain'], source_item_token2id
        )
        self.target_kg_head_idx, self.target_kg_tail_idx, self.target_kg_pair_weight = self._build_kg_item_pairs(
            config['target_domain'], target_item_token2id
        )
        source_avg_w = float(self.source_kg_pair_weight.mean().item()) if self.source_kg_pair_weight.numel() > 0 else 0.0
        target_avg_w = float(self.target_kg_pair_weight.mean().item()) if self.target_kg_pair_weight.numel() > 0 else 0.0
        self.logger.info(
            f'BiTGCF KG pairs loaded - source: {self.source_kg_head_idx.numel()}, '
            f'target: {self.target_kg_head_idx.numel()}, kg_reg_weight: {self.kg_reg_weight}, '
            f'avg_pair_weight(source/target)=({source_avg_w:.4f}/{target_avg_w:.4f})'
        )

        # storage variables for full sort evaluation acceleration
        self.target_restore_user_e = None
        self.target_restore_item_e = None

        # parameters initialization
        self.apply(xavier_normal_initialization)
        self.other_parameter_name = ['target_restore_user_e', 'target_restore_item_e']

    def get_norm_adj_mat(self, interaction_matrix, n_users=None, n_items=None):
        # build adj matrix
        if n_users == None or n_items == None:
            n_users, n_items = interaction_matrix.shape
        A = sp.dok_matrix((n_users + n_items, n_users + n_items), dtype=np.float32)
        inter_M = interaction_matrix
        inter_M_t = interaction_matrix.transpose()
        
        rows = np.concatenate([inter_M.row, inter_M_t.row + n_users])
        cols = np.concatenate([inter_M.col + n_users, inter_M_t.col])
        data = np.ones(len(rows), dtype=np.float32)
        A = sp.coo_matrix((data, (rows, cols)), shape=(n_users + n_items, n_users + n_items))
        
        # norm adj matrix
        sumArr = (A > 0).sum(axis=1)
        # add epsilon to avoid divide by zero Warning
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        # covert norm_adj matrix to tensor
        L = sp.coo_matrix(L)
        row = L.row
        col = L.col
        indices = torch.LongTensor(np.vstack((row, col)))
        values = torch.FloatTensor(L.data)
        
        SparseL = torch.sparse_coo_tensor(indices, values, torch.Size(L.shape))
        SparseL = SparseL.coalesce().float()
        
        return SparseL

    def get_ego_embeddings(self, domain='source'):
        if domain == 'source':
            user_embeddings = self.source_user_embedding.weight
            item_embeddings = self.source_item_embedding.weight
            norm_adj_matrix = self.source_norm_adj_matrix
        else:
            user_embeddings = self.target_user_embedding.weight
            item_embeddings = self.target_item_embedding.weight
            norm_adj_matrix = self.target_norm_adj_matrix
        ego_embeddings = torch.cat([user_embeddings, item_embeddings], dim=0)
        return ego_embeddings, norm_adj_matrix

    def graph_layer(self, adj_matrix, all_embeddings):
    
        # disable AMP for sparse matmul
        with torch.amp.autocast("cuda", enabled=False):
    
            adj_matrix = adj_matrix.float()
            all_embeddings = all_embeddings.float()
    
            if adj_matrix.is_sparse:
                adj_matrix = adj_matrix.coalesce()
    
            side_embeddings = torch.sparse.mm(adj_matrix, all_embeddings)
    
            new_embeddings = side_embeddings + all_embeddings * side_embeddings
            new_embeddings = all_embeddings + new_embeddings
            new_embeddings = self.dropout(new_embeddings)
    
        return new_embeddings

    def transfer_layer(self, source_all_embeddings, target_all_embeddings):
        source_user_embeddings, source_item_embeddings = torch.split(source_all_embeddings, [self.total_num_users, self.total_num_items])
        target_user_embeddings, target_item_embeddings = torch.split(target_all_embeddings, [self.total_num_users, self.total_num_items])

        source_user_embeddings_lam = self.domain_lambda_source * source_user_embeddings + (1 - self.domain_lambda_source) * target_user_embeddings
        target_user_embeddings_lam = self.domain_lambda_target * target_user_embeddings + (1 - self.domain_lambda_target) * source_user_embeddings
        source_item_embeddings_lam = self.domain_lambda_source * source_item_embeddings + (1 - self.domain_lambda_source) * target_item_embeddings
        target_item_embeddings_lam = self.domain_lambda_target * target_item_embeddings + (1 - self.domain_lambda_target) * source_item_embeddings

        source_user_laplace = self.source_user_degree_count
        target_user_laplace = self.target_user_degree_count
        user_laplace = source_user_laplace + target_user_laplace + 1e-7
        source_user_embeddings_lap = (source_user_laplace * source_user_embeddings + target_user_laplace * target_user_embeddings) / user_laplace
        target_user_embeddings_lap = source_user_embeddings_lap
        source_item_laplace = self.source_item_degree_count
        target_item_laplace = self.target_item_degree_count
        item_laplace = source_item_laplace + target_item_laplace + 1e-7
        source_item_embeddings_lap = (source_item_laplace * source_item_embeddings + target_item_laplace * target_item_embeddings) / item_laplace
        target_item_embeddings_lap = source_item_embeddings_lap

        source_specific_user_embeddings = source_user_embeddings[self.overlapped_num_users:]
        target_specific_user_embeddings = target_user_embeddings[self.overlapped_num_users:]
        source_specific_item_embeddings = source_item_embeddings[self.overlapped_num_items:]
        target_specific_item_embeddings = target_item_embeddings[self.overlapped_num_items:]
        source_overlap_user_embeddings = (source_user_embeddings_lam[:self.overlapped_num_users] + source_user_embeddings_lap[:self.overlapped_num_users]) / 2
        target_overlap_user_embeddings = (target_user_embeddings_lam[:self.overlapped_num_users] + target_user_embeddings_lap[:self.overlapped_num_users]) / 2
        source_overlap_item_embeddings = (source_item_embeddings_lam[:self.overlapped_num_items] + source_item_embeddings_lap[:self.overlapped_num_items]) / 2
        target_overlap_item_embeddings = (target_item_embeddings_lam[:self.overlapped_num_items] + target_item_embeddings_lap[:self.overlapped_num_items]) / 2
        source_transfer_user_embeddings = torch.cat([source_overlap_user_embeddings, source_specific_user_embeddings], dim=0)
        target_transfer_user_embeddings = torch.cat([target_overlap_user_embeddings, target_specific_user_embeddings], dim=0)
        source_transfer_item_embeddings = torch.cat([source_overlap_item_embeddings, source_specific_item_embeddings], dim=0)
        target_transfer_item_embeddings = torch.cat([target_overlap_item_embeddings, target_specific_item_embeddings], dim=0)

        source_alltransfer_embeddings = torch.cat([source_transfer_user_embeddings, source_transfer_item_embeddings], dim=0)
        target_alltransfer_embeddings = torch.cat([target_transfer_user_embeddings, target_transfer_item_embeddings], dim=0)
        return source_alltransfer_embeddings, target_alltransfer_embeddings

    @staticmethod
    def _find_col(df, base_name):
        for col in df.columns:
            if col == base_name or col.startswith(base_name + ':'):
                return col
        return None

    @staticmethod
    def _normalize_token(token):
        if token is None:
            return ''
        return str(token).strip()

    @staticmethod
    def _resolve_domain_file_path(domain_cfg, extension):
        dataset_name = domain_cfg.get('dataset')
        data_path = domain_cfg.get('data_path')
        if not dataset_name or not data_path:
            return None

        candidates = [
            os.path.join(data_path, f'{dataset_name}.{extension}'),
            os.path.join(data_path, dataset_name, f'{dataset_name}.{extension}')
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path
        return None

    def _build_kg_item_pairs(self, domain_cfg, item_token2id):
        empty_tensor = torch.empty(0, dtype=torch.long, device=self.device)
        empty_weight = torch.empty(0, dtype=torch.float32, device=self.device)
        if not item_token2id:
            return empty_tensor, empty_tensor, empty_weight

        link_path = self._resolve_domain_file_path(domain_cfg, 'link')
        kg_path = self._resolve_domain_file_path(domain_cfg, 'kg')
        if link_path is None or kg_path is None:
            return empty_tensor, empty_tensor, empty_weight

        link_df = pd.read_csv(link_path, sep='\t', dtype=str)
        kg_df = pd.read_csv(kg_path, sep='\t', dtype=str)

        item_col = self._find_col(link_df, 'item_id')
        entity_col = self._find_col(link_df, 'entity_id')
        head_col = self._find_col(kg_df, 'head_id')
        tail_col = self._find_col(kg_df, 'tail_id')

        if None in (item_col, entity_col, head_col, tail_col):
            return empty_tensor, empty_tensor, empty_weight

        entity_to_item = {}
        for item_token, entity_token in zip(link_df[item_col].values, link_df[entity_col].values):
            item_token = self._normalize_token(item_token)
            entity_token = self._normalize_token(entity_token)
            if item_token in item_token2id and entity_token:
                entity_to_item[entity_token] = int(item_token2id[item_token])

        pair_scores = {}
        direct_pairs = 0
        inferred_pairs = 0
        tail_to_items = {}
        for head_entity, tail_entity in zip(kg_df[head_col].values, kg_df[tail_col].values):
            head_entity = self._normalize_token(head_entity)
            tail_entity = self._normalize_token(tail_entity)
            if not head_entity or not tail_entity:
                continue

            h_idx = entity_to_item.get(head_entity)
            t_idx = entity_to_item.get(tail_entity)

            if h_idx is not None and t_idx is not None and h_idx != t_idx:
                key = (h_idx, t_idx) if h_idx < t_idx else (t_idx, h_idx)
                pair_scores[key] = pair_scores.get(key, 0.0) + self.kg_direct_pair_weight
                direct_pairs += 1
                continue

            # Most tourism KG triples are item -> attribute.
            # Build item-item supervision from shared tail attributes.
            if h_idx is not None:
                tail_to_items.setdefault(tail_entity, set()).add(h_idx)
            if t_idx is not None:
                tail_to_items.setdefault(head_entity, set()).add(t_idx)

        used_tails = 0
        skipped_tails = 0
        for item_set in tail_to_items.values():
            item_freq = len(item_set)
            if item_freq < self.kg_tail_min_freq or item_freq > self.kg_tail_max_freq:
                skipped_tails += 1
                continue
            used_tails += 1
            base_weight = self.kg_attr_pair_weight / float(np.log1p(item_freq))
            item_list = list(item_set)
            for i in range(len(item_list)):
                for j in range(i + 1, len(item_list)):
                    h_idx = item_list[i]
                    t_idx = item_list[j]
                    if h_idx == t_idx:
                        continue
                    key = (h_idx, t_idx) if h_idx < t_idx else (t_idx, h_idx)
                    pair_scores[key] = pair_scores.get(key, 0.0) + base_weight
                    inferred_pairs += 1

        if not pair_scores:
            return empty_tensor, empty_tensor, empty_weight

        neighbors = {}
        for (h_idx, t_idx), score in pair_scores.items():
            neighbors.setdefault(h_idx, []).append((t_idx, score))
            neighbors.setdefault(t_idx, []).append((h_idx, score))

        directed_pairs = {}
        for item_idx, item_neighbors in neighbors.items():
            item_neighbors.sort(key=lambda x: x[1], reverse=True)
            for nbr_idx, score in item_neighbors[: self.kg_topk_per_item]:
                prev = directed_pairs.get((item_idx, nbr_idx), 0.0)
                if score > prev:
                    directed_pairs[(item_idx, nbr_idx)] = score

        if not directed_pairs:
            return empty_tensor, empty_tensor, empty_weight

        head_idx = []
        tail_idx = []
        pair_weight = []
        for (h_idx, t_idx), score in directed_pairs.items():
            head_idx.append(h_idx)
            tail_idx.append(t_idx)
            pair_weight.append(score)

        pair_weight = np.asarray(pair_weight, dtype=np.float32)
        pair_weight = pair_weight / (pair_weight.max() + 1e-8)

        self.logger.info(
            f"BiTGCF KG pair builder [{domain_cfg.get('dataset', 'unknown')}] "
            f"mapped_items={len(entity_to_item)}, direct_pairs={direct_pairs}, "
            f"inferred_pairs={inferred_pairs}, raw_unique_pairs={len(pair_scores)}, "
            f"selected_directed_pairs={len(directed_pairs)}, used_tails={used_tails}, "
            f"skipped_tails={skipped_tails}"
        )
        return (
            torch.tensor(head_idx, dtype=torch.long, device=self.device),
            torch.tensor(tail_idx, dtype=torch.long, device=self.device),
            torch.tensor(pair_weight, dtype=torch.float32, device=self.device)
        )

    def _kg_pairwise_loss(self, item_embeddings, head_idx, tail_idx, pair_weight):
        if head_idx.numel() == 0:
            return torch.tensor(0.0, device=self.device)

        if pair_weight.numel() == 0:
            pair_weight = torch.ones_like(head_idx, dtype=torch.float32)

        if head_idx.numel() > self.kg_batch_size:
            sample_prob = pair_weight / (pair_weight.sum() + 1e-8)
            sample_idx = torch.multinomial(sample_prob, self.kg_batch_size, replacement=False)
            head_idx = head_idx[sample_idx]
            tail_idx = tail_idx[sample_idx]
            pair_weight = pair_weight[sample_idx]

        head_emb = item_embeddings[head_idx]
        tail_emb = item_embeddings[tail_idx]
        pair_distance = 1.0 - F.cosine_similarity(head_emb, tail_emb, dim=1)
        return (pair_weight * pair_distance).sum() / (pair_weight.sum() + 1e-8)

    def forward(self):
        source_all_embeddings, source_norm_adj_matrix = self.get_ego_embeddings(domain='source')
        target_all_embeddings, target_norm_adj_matrix = self.get_ego_embeddings(domain='target')

        source_embeddings_list = [source_all_embeddings]
        target_embeddings_list = [target_all_embeddings]
        for layer_idx in range(self.n_layers):
            source_all_embeddings = self.graph_layer(source_norm_adj_matrix, source_all_embeddings)
            target_all_embeddings = self.graph_layer(target_norm_adj_matrix, target_all_embeddings)

            source_all_embeddings, target_all_embeddings = self.transfer_layer(source_all_embeddings, target_all_embeddings)

            source_norm_embeddings = nn.functional.normalize(source_all_embeddings, p=2, dim=1)
            target_norm_embeddings = nn.functional.normalize(target_all_embeddings, p=2, dim=1)
            source_embeddings_list.append(source_norm_embeddings)
            target_embeddings_list.append(target_norm_embeddings)

        if self.connect_way == 'concat':
            source_lightgcn_all_embeddings = torch.cat(source_embeddings_list, 1)
            target_lightgcn_all_embeddings = torch.cat(target_embeddings_list, 1)
        elif self.connect_way == 'mean':
            source_lightgcn_all_embeddings = torch.stack(source_embeddings_list, dim=1)
            source_lightgcn_all_embeddings = torch.mean(source_lightgcn_all_embeddings, dim=1)
            target_lightgcn_all_embeddings = torch.stack(target_embeddings_list, dim=1)
            target_lightgcn_all_embeddings = torch.mean(target_lightgcn_all_embeddings, dim=1)

        source_user_all_embeddings, source_item_all_embeddings = torch.split(source_lightgcn_all_embeddings,
                                                                   [self.total_num_users, self.total_num_items])
        target_user_all_embeddings, target_item_all_embeddings = torch.split(target_lightgcn_all_embeddings,
                                                                   [self.total_num_users, self.total_num_items])

        return source_user_all_embeddings, source_item_all_embeddings, target_user_all_embeddings, target_item_all_embeddings

    def calculate_loss(self, interaction):
        self.init_restore_e()
        source_user_all_embeddings, source_item_all_embeddings, target_user_all_embeddings, target_item_all_embeddings = self.forward()

        losses = []

        source_user = interaction[self.SOURCE_USER_ID]
        source_item = interaction[self.SOURCE_ITEM_ID]
        source_label = interaction[self.SOURCE_LABEL]

        target_user = interaction[self.TARGET_USER_ID]
        target_item = interaction[self.TARGET_ITEM_ID]
        target_label = interaction[self.TARGET_LABEL]

        source_u_embeddings = source_user_all_embeddings[source_user]
        source_i_embeddings = source_item_all_embeddings[source_item]
        target_u_embeddings = target_user_all_embeddings[target_user]
        target_i_embeddings = target_item_all_embeddings[target_item]

        # calculate BCE Loss in source domain
        source_output = torch.mul(source_u_embeddings, source_i_embeddings).sum(dim=1)
        source_bce_loss = self.loss(source_output, source_label)

        # calculate Reg Loss in source domain
        u_ego_embeddings = self.source_user_embedding(source_user)
        i_ego_embeddings = self.source_item_embedding(source_item)
        source_reg_loss = self.reg_loss(u_ego_embeddings, i_ego_embeddings)

        source_kg_loss = self._kg_pairwise_loss(
            source_item_all_embeddings,
            self.source_kg_head_idx,
            self.source_kg_tail_idx,
            self.source_kg_pair_weight
        )

        source_loss = source_bce_loss + self.reg_weight * source_reg_loss + self.kg_reg_weight * source_kg_loss
        losses.append(source_loss)

        # calculate BCE Loss in target domain
        target_output = torch.mul(target_u_embeddings, target_i_embeddings).sum(dim=1)
        target_bce_loss = self.loss(target_output, target_label)

        # calculate Reg Loss in target domain
        u_ego_embeddings = self.target_user_embedding(target_user)
        i_ego_embeddings = self.target_item_embedding(target_item)
        target_reg_loss = self.reg_loss(u_ego_embeddings, i_ego_embeddings)

        target_kg_loss = self._kg_pairwise_loss(
            target_item_all_embeddings,
            self.target_kg_head_idx,
            self.target_kg_tail_idx,
            self.target_kg_pair_weight
        )

        target_loss = target_bce_loss + self.reg_weight * target_reg_loss + self.kg_reg_weight * target_kg_loss
        losses.append(target_loss)

        return tuple(losses)

    def predict(self, interaction):
        result = []
        _, _, target_user_all_embeddings, target_item_all_embeddings = self.forward()
        user = interaction[self.TARGET_USER_ID]
        item = interaction[self.TARGET_ITEM_ID]

        u_embeddings = target_user_all_embeddings[user]
        i_embeddings = target_item_all_embeddings[item]

        scores = torch.mul(u_embeddings, i_embeddings).sum(dim=1)
        return scores

    def full_sort_predict(self, interaction):
        user = interaction[self.TARGET_USER_ID]

        restore_user_e, restore_item_e = self.get_restore_e()
        u_embeddings = restore_user_e[user]
        i_embeddings = restore_item_e[:self.target_num_items]

        scores = torch.matmul(u_embeddings, i_embeddings.transpose(0, 1))
        return scores.view(-1)

    def init_restore_e(self):
        # clear the storage variable when training
        if self.target_restore_user_e is not None or self.target_restore_item_e is not None:
            self.target_restore_user_e, self.target_restore_item_e = None, None

    def get_restore_e(self):
        if self.target_restore_user_e is None or self.target_restore_item_e is None:
            _, _, self.target_restore_user_e, self.target_restore_item_e = self.forward()
        return self.target_restore_user_e, self.target_restore_item_e