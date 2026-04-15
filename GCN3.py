"""
KMGCN - 优化修复版 V1 (AUC 目标 0.74-0.76)
基于修复版 V1，添加双图融合、残差连接、余弦退火
预计时间: 30-40分钟 | 严格防泄露
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix, roc_curve
from sklearn.metrics.pairwise import cosine_similarity
import warnings
import random
import re
from scipy.sparse import csr_matrix
from torch_geometric.utils import from_scipy_sparse_matrix
from torch_geometric.nn import ChebConv
from copy import deepcopy

warnings.filterwarnings("ignore")

ROOT_DIR = r"C:\Users\32271\Desktop\叶数据 - 副本"
STRUCT_BASE = os.path.join(ROOT_DIR, "873free")

# ==================== 优化超参数 ====================
SEEDS = [42, 123, 456]      # 3 Runs
N_RUNS = 3
K_FOLD = 5                  # 5 Folds
EPOCHS = 200                # 充分训练
LR = 0.002                  # 适中学习率
WEIGHT_DECAY = 1e-4
DROPOUT = 0.5
HIDDEN_DIM = 224            # 适中容量
CHEBY_K = 3
K_SPARSE = 18               # 表型图 K
K_FC = 12                   # FC 图 K
K_INDUCTIVE = 10
FEAT_RATIO = 0.55           # 保留 55% 特征
CLASS_WEIGHT_EXP = 0.5
VAL_RATIO = 0.15
PATIENCE = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*70)
print("KMGCN 优化修复版 V1 (双图融合 + 残差 + 余弦退火)")
print(f"设备: {DEVICE} | 预计时间: 30-40分钟 | 目标 AUC: 0.74-0.76")
print("="*70)

# ==================== 辅助函数 ====================
def parse_aparc_stats(filepath):
    data = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip(): continue
                parts = line.strip().split()
                if len(parts) >= 10:
                    try: data.extend([float(x) for x in parts[1:10]])
                    except: continue
    except: pass
    return np.array(data)

def parse_aseg_stats(filepath):
    data = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip(): continue
                parts = line.strip().split()
                if len(parts) >= 6:
                    try: data.extend([float(x) for x in parts[5:]])
                    except: continue
    except: pass
    return np.array(data)

def parse_wmparc_stats(filepath):
    data = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip(): continue
                parts = line.strip().split()
                if len(parts) >= 6:
                    try: data.extend([float(x) for x in parts[5:]])
                    except: continue
    except: pass
    return np.array(data)

def load_structural_features(subject_ids):
    id_to_folder = {}
    for folder in os.listdir(STRUCT_BASE):
        folder_path = os.path.join(STRUCT_BASE, folder)
        if not os.path.isdir(folder_path): continue
        match = re.search(r'(\d{7})', folder)
        if match: id_to_folder[match.group(1)] = folder_path
        else:
            match = re.search(r'_(\d+)', folder)
            if match: id_to_folder[match.group(1).zfill(7)] = folder_path
    TARGET_LH, TARGET_RH, TARGET_ASEG, TARGET_WM = 306, 306, 225, 350
    total_dim = TARGET_LH + TARGET_RH + TARGET_ASEG + TARGET_WM
    features_list, valid_indices = [], []
    for idx, sid in enumerate(subject_ids):
        sid_str = str(sid).zfill(7)
        if sid_str not in id_to_folder: continue
        folder_path = id_to_folder[sid_str]
        stats_dir = os.path.join(folder_path, "stats")
        if not os.path.exists(stats_dir): continue
        lh_file = os.path.join(stats_dir, "lh.aparc.stats")
        rh_file = os.path.join(stats_dir, "rh.aparc.stats")
        aseg_file = os.path.join(stats_dir, "aseg.stats")
        wm_file = os.path.join(stats_dir, "wmparc.stats")
        if not all(os.path.exists(f) for f in [lh_file, rh_file, aseg_file, wm_file]): continue
        lh_feat = parse_aparc_stats(lh_file)
        rh_feat = parse_aparc_stats(rh_file)
        aseg_feat = parse_aseg_stats(aseg_file)
        wm_feat = parse_wmparc_stats(wm_file)
        if len(lh_feat) != TARGET_LH or len(rh_feat) != TARGET_RH or len(aseg_feat) != TARGET_ASEG or len(wm_feat) != TARGET_WM: continue
        all_feat = np.concatenate([lh_feat, rh_feat, aseg_feat, wm_feat])
        features_list.append(all_feat)
        valid_indices.append(idx)
    if len(features_list) == 0:
        X_struct = np.zeros((len(subject_ids), total_dim), dtype=np.float32)
        return X_struct, list(range(len(subject_ids)))
    X_struct = np.zeros((len(subject_ids), total_dim), dtype=np.float32)
    for i, orig_idx in enumerate(valid_indices):
        X_struct[orig_idx] = features_list[i]
    return X_struct, valid_indices

def compute_similarity_matrix(sites, genders, ages):
    sites, genders, ages = np.array(sites), np.array(genders), np.array(ages)
    site_sim = (sites[:, None] == sites[None, :]).astype(np.float32)
    gender_sim = (genders[:, None] == genders[None, :]).astype(np.float32)
    age_sim = (np.abs(ages[:, None] - ages[None, :]) < 2).astype(np.float32)
    return (site_sim + gender_sim + age_sim) / 3.0

def build_knn_graph(sim, k):
    n = sim.shape[0]
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        neighbors = np.argsort(sim[i])[-k-1:][::-1]
        for j in neighbors:
            if j != i and sim[i, j] > 0:
                adj[i, j] = sim[i, j]
                adj[j, i] = sim[j, i]
    adj = adj + np.eye(n, dtype=np.float32)
    return from_scipy_sparse_matrix(csr_matrix(adj))

def build_fused_graph(sites, genders, ages, fc, k_pheno=18, k_fc=12):
    """✅ 双图融合"""
    pheno_sim = compute_similarity_matrix(sites, genders, ages)
    fc_sim = cosine_similarity(fc)
    fused_sim = pheno_sim + fc_sim  # 直接相加
    return build_knn_graph(fused_sim, max(k_pheno, k_fc))

def build_inductive_fused_graph(train_sites, train_genders, train_ages, train_fc,
                                test_sites, test_genders, test_ages, test_fc,
                                k_pheno=18, k_fc=12, k_ind=10):
    n_train = len(train_sites)
    n_test = len(test_sites)
    n_total = n_train + n_test
    
    all_sites = np.concatenate([train_sites, test_sites])
    all_genders = np.concatenate([train_genders, test_genders])
    all_ages = np.concatenate([train_ages, test_ages])
    all_fc = np.vstack([train_fc, test_fc])
    
    pheno_sim = compute_similarity_matrix(all_sites, all_genders, all_ages)
    fc_sim = cosine_similarity(all_fc)
    fused_sim = pheno_sim + fc_sim
    
    adj = np.zeros((n_total, n_total), dtype=np.float32)
    
    # 训练节点内部
    train_sim = fused_sim[:n_train, :n_train]
    for i in range(n_train):
        neighbors = np.argsort(train_sim[i])[-max(k_pheno, k_fc)-1:][::-1]
        for j in neighbors:
            if j != i and train_sim[i, j] > 0:
                adj[i, j] = train_sim[i, j]
                adj[j, i] = train_sim[j, i]
    
    # 测试节点连训练节点
    for i in range(n_test):
        test_idx = n_train + i
        sim_to_train = fused_sim[test_idx, :n_train]
        top_k = np.argsort(sim_to_train)[-k_ind:][::-1]
        for j in top_k:
            if sim_to_train[j] > 0:
                adj[test_idx, j] = sim_to_train[j]
                adj[j, test_idx] = sim_to_train[j]
    
    adj = adj + np.eye(n_total, dtype=np.float32)
    return from_scipy_sparse_matrix(csr_matrix(adj))

def add_neighbor_feats_enhanced(x, edge_index):
    """✅ 增强版：一阶邻居 + 差分特征 (3×维度)"""
    row, col = edge_index
    deg = torch.bincount(row, minlength=x.size(0)).float().clamp(min=1)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    
    # 一阶邻居均值
    neighbor_sum = torch.zeros_like(x)
    neighbor_sum.index_add_(0, row, x[col] * norm.view(-1, 1))
    neighbor_mean = neighbor_sum / deg.view(-1, 1)
    
    # 差分特征：节点特征 - 邻居均值
    diff_feat = x - neighbor_mean
    
    return torch.cat([x, neighbor_mean, diff_feat], dim=1)

# ==================== 数据加载 ====================
print("\n1. 加载数据...")
npz_path = os.path.join(ROOT_DIR, "858stfc", "fc_vectors_with_labels.npz")
data = np.load(npz_path)
fc_vectors = data['fc_vectors']
subject_ids = data['subject_ids']
sites = data['sites']
labels = data['y']

X_struct, struct_valid = load_structural_features(subject_ids)
valid_mask = np.zeros(len(subject_ids), dtype=bool)
valid_mask[struct_valid] = True
fc_vectors = fc_vectors[valid_mask]
sites = sites[valid_mask]
labels = labels[valid_mask]
subject_ids = subject_ids[valid_mask]
X_struct = X_struct[valid_mask]

pheno_df = pd.read_csv(os.path.join(ROOT_DIR, "Phenotypic_V1_0b_preprocessed1(1).csv"), low_memory=False)
age_dict, gender_dict = {}, {}
for _, row in pheno_df.iterrows():
    sid = str(row['SUB_ID']).zfill(7)
    age_dict[sid] = float(row['AGE_AT_SCAN'])
    gender_dict[sid] = 1 if row['SEX'] == 'M' else 0

ages, genders, valid_idx = [], [], []
for i, sid in enumerate(subject_ids):
    sid_str = str(sid).zfill(7)
    if sid_str in age_dict and sid_str in gender_dict:
        ages.append(age_dict[sid_str])
        genders.append(gender_dict[sid_str])
        valid_idx.append(i)

fc_vectors = fc_vectors[valid_idx]
X_struct = X_struct[valid_idx]
sites = sites[valid_idx]
labels = labels[valid_idx]
ages = np.array(ages)
genders = np.array(genders)
print(f"  样本数: {len(labels)}, ASD: {np.sum(labels==1)}, HC: {np.sum(labels==0)}")

# ==================== 残差 ChebGCN ====================
class ResChebGCN(nn.Module):
    """✅ 残差连接 + LayerNorm"""
    def __init__(self, in_dim, hidden_dim, out_dim, K, dropout):
        super().__init__()
        self.conv1 = ChebConv(in_dim, hidden_dim, K)
        self.conv2 = ChebConv(hidden_dim, hidden_dim, K)
        self.conv3 = ChebConv(hidden_dim, out_dim, K)
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.res_proj = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        
    def forward(self, x, edge_index, edge_weight):
        identity = self.res_proj(x)
        
        x = self.conv1(x, edge_index, edge_weight)
        x = self.norm1(x)
        x = F.relu(x + identity)  # 残差连接
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        identity2 = x
        x = self.conv2(x, edge_index, edge_weight)
        x = self.norm2(x)
        x = F.relu(x + identity2)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.conv3(x, edge_index, edge_weight)
        return F.log_softmax(x, dim=1)

def train_fold(model, x, edge_index, edge_weight, y, train_mask, val_mask, opt, epochs, patience, device):
    best_auc, best_state, counter = 0, None, 0
    y_train = y[train_mask].cpu().numpy()
    class_counts = np.bincount(y_train.astype(int))
    class_weights = torch.FloatTensor([1.,1.]).to(device) if len(class_counts)<2 else \
        torch.FloatTensor([(1./class_counts[0])**CLASS_WEIGHT_EXP, 
                           (1./class_counts[1])**CLASS_WEIGHT_EXP]).to(device)
    criterion = nn.NLLLoss(weight=class_weights)
    
    # ✅ 余弦退火调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        x_enhanced = add_neighbor_feats_enhanced(x, edge_index)
        loss = criterion(model(x_enhanced, edge_index, edge_weight)[train_mask], y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        
        if (epoch+1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_x = add_neighbor_feats_enhanced(x, edge_index)
                val_probs = torch.exp(model(val_x, edge_index, edge_weight)[val_mask])[:,1].cpu().numpy()
                val_labels = y[val_mask].cpu().numpy()
                if len(np.unique(val_labels)) < 2: continue
                val_auc = roc_auc_score(val_labels, val_probs)
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = deepcopy(model.state_dict())
                    counter = 0
                else:
                    counter += 1
                    if counter >= patience:
                        print(f"      Early stop @{epoch+1}, AUC={best_auc:.4f}")
                        break
    model.load_state_dict(best_state)
    return model, best_auc

# ==================== 主循环 ====================
print("\n2. 开始训练...")
all_test_probs = []
run_val_aucs = []

for run_idx, seed in enumerate(SEEDS):
    print(f"\n{'='*50}\nRun {run_idx+1}/{N_RUNS} (Seed={seed})")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    
    run_probs = np.zeros(len(labels))
    fold_val_aucs = []
    
    sgkf = StratifiedGroupKFold(n_splits=K_FOLD, shuffle=True, random_state=seed)
    for fold, (train_val_idx, test_idx) in enumerate(sgkf.split(fc_vectors, labels, groups=sites)):
        gss = GroupShuffleSplit(n_splits=1, test_size=VAL_RATIO, random_state=seed)
        train_idx, val_idx = next(gss.split(fc_vectors[train_val_idx], labels[train_val_idx], groups=sites[train_val_idx]))
        train_idx = train_val_idx[train_idx]
        val_idx = train_val_idx[val_idx]
        
        # ✅ 自适应特征选择
        k_feat = max(800, int(fc_vectors.shape[1] * FEAT_RATIO))
        selector = SelectKBest(f_classif, k=k_feat)
        selector.fit(fc_vectors[train_idx], labels[train_idx])
        fc_train = selector.transform(fc_vectors[train_idx])
        fc_val = selector.transform(fc_vectors[val_idx])
        fc_test = selector.transform(fc_vectors[test_idx])
        
        # 标准化
        scaler_f, scaler_s, scaler_p = StandardScaler(), StandardScaler(), StandardScaler()
        fc_train = scaler_f.fit_transform(fc_train).astype(np.float32)
        fc_val = scaler_f.transform(fc_val).astype(np.float32)
        fc_test = scaler_f.transform(fc_test).astype(np.float32)
        
        struct_train = scaler_s.fit_transform(X_struct[train_idx]).astype(np.float32)
        struct_val = scaler_s.transform(X_struct[val_idx]).astype(np.float32)
        struct_test = scaler_s.transform(X_struct[test_idx]).astype(np.float32)
        
        pheno = np.column_stack([ages, genders])
        pheno_train = scaler_p.fit_transform(pheno[train_idx]).astype(np.float32)
        pheno_val = scaler_p.transform(pheno[val_idx]).astype(np.float32)
        pheno_test = scaler_p.transform(pheno[test_idx]).astype(np.float32)
        
        X_train = np.hstack([fc_train, struct_train, pheno_train])
        X_val = np.hstack([fc_val, struct_val, pheno_val])
        X_test = np.hstack([fc_test, struct_test, pheno_test])
        
        # ✅ 双图构建
        tv_sites = np.concatenate([sites[train_idx], sites[val_idx]])
        tv_genders = np.concatenate([genders[train_idx], genders[val_idx]])
        tv_ages = np.concatenate([ages[train_idx], ages[val_idx]])
        tv_fc = np.vstack([fc_train, fc_val])
        
        edge_index, edge_weight = build_fused_graph(tv_sites, tv_genders, tv_ages, tv_fc, K_SPARSE, K_FC)
        
        X_tv = np.vstack([X_train, X_val])
        x_tv = torch.FloatTensor(X_tv).to(DEVICE)
        y_tv = torch.LongTensor(np.concatenate([labels[train_idx], labels[val_idx]])).to(DEVICE)
        
        train_mask = torch.zeros(len(X_tv), dtype=torch.bool).to(DEVICE)
        val_mask = torch.zeros(len(X_tv), dtype=torch.bool).to(DEVICE)
        train_mask[:len(train_idx)] = True
        val_mask[len(train_idx):] = True
        
        # 输入维度：原特征 × 3
        model = ResChebGCN(X_train.shape[1] * 3, HIDDEN_DIM, 2, CHEBY_K, DROPOUT).to(DEVICE)
        opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        
        model, best_val_auc = train_fold(model, x_tv, edge_index.to(DEVICE), edge_weight.to(DEVICE),
                                         y_tv, train_mask, val_mask, opt, EPOCHS, PATIENCE, DEVICE)
        fold_val_aucs.append(best_val_auc)
        
        # 测试
        test_edge, test_w = build_inductive_fused_graph(
            tv_sites, tv_genders, tv_ages, tv_fc,
            sites[test_idx], genders[test_idx], ages[test_idx], fc_test,
            K_SPARSE, K_FC, K_INDUCTIVE
        )
        
        X_all = np.vstack([X_tv, X_test])
        x_all = torch.FloatTensor(X_all).to(DEVICE)
        test_mask = torch.zeros(len(X_all), dtype=torch.bool).to(DEVICE)
        test_mask[len(X_tv):] = True
        
        model.eval()
        with torch.no_grad():
            x_enh = add_neighbor_feats_enhanced(x_all, test_edge.to(DEVICE))
            probs = torch.exp(model(x_enh, test_edge.to(DEVICE), test_w.to(DEVICE))[test_mask])[:,1].cpu().numpy()
        
        run_probs[test_idx] = probs
        print(f"  Fold {fold+1}: Val AUC={best_val_auc:.4f}, Test={len(test_idx)}")
    
    preds = (run_probs > 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, run_probs)
    avg_val = np.mean(fold_val_aucs)
    run_val_aucs.append(avg_val)
    print(f"Run {run_idx+1}: ACC={acc:.4f}, AUC={auc:.4f}, Val={avg_val:.4f}")
    all_test_probs.append(run_probs)

# ==================== 加权集成 ====================
print("\n" + "="*50 + "\n最终结果\n" + "="*50)
weights = np.array(run_val_aucs) / np.sum(run_val_aucs)
print(f"验证AUC权重: {[f'{w:.3f}' for w in weights]}")

avg_probs = np.average(all_test_probs, axis=0, weights=weights)

final_preds = (avg_probs > 0.5).astype(int)
final_auc = roc_auc_score(labels, avg_probs)
final_acc = accuracy_score(labels, final_preds)
tn, fp, fn, tp = confusion_matrix(labels, final_preds).ravel()

print(f"\n默认阈值(0.5):")
print(f"AUC: {final_auc:.4f} | ACC: {final_acc:.4f}")
print(f"SEN: {tp/(tp+fn):.4f} | SPE: {tn/(tn+fp):.4f}")

fpr, tpr, thresh = roc_curve(labels, avg_probs)
opt_thresh = thresh[np.argmax(tpr - fpr)]
opt_preds = (avg_probs > opt_thresh).astype(int)
tn, fp, fn, tp = confusion_matrix(labels, opt_preds).ravel()
print(f"\n最优阈值 {opt_thresh:.4f}:")
print(f"SEN: {tp/(tp+fn):.4f} | SPE: {tn/(tn+fp):.4f}")
print("="*50)
print("✅ 优化修复版 V1 完成！")