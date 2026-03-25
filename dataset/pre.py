import os
import pandas as pd
import numpy as np
import torch
import json
import ast
import datetime
from tqdm import tqdm
from collections import Counter

def normalize(data):
    range_val = np.max(data) - np.min(data)
    if range_val == 0:
        return np.zeros_like(data)
    return (data - np.min(data)) / range_val

def robust_parse(string_data):
    if not isinstance(string_data, str):
        return string_data
    try:
        return json.loads(string_data)
    except json.JSONDecodeError:
        return ast.literal_eval(string_data)

def extract_step_dynamics(time_seq, dist_seq):
    time_seq = np.array(time_seq, dtype=float)
    dist_seq = np.array(dist_seq, dtype=float)
    
    delta_t = np.zeros_like(time_seq)
    if len(time_seq) > 1:
        delta_t[1:] = time_seq[1:] - time_seq[:-1]
    
    delta_d = dist_seq 
    
    inst_speed = np.zeros_like(delta_d)
    valid_mask = delta_t > 0  
    inst_speed[valid_mask] = delta_d[valid_mask] / delta_t[valid_mask]
    
    delta_t_norm = normalize(delta_t)
    delta_d_norm = normalize(delta_d)
    speed_norm = normalize(inst_speed)
    
    cum_t = np.zeros_like(time_seq)
    if len(time_seq) > 0:
        cum_t = (time_seq - time_seq[0]) / 60.0 
    cum_d = np.cumsum(delta_d) / 1000.0 
    
    return delta_t_norm, delta_d_norm, speed_norm, cum_t, cum_d

def process_road_features(edge_csv_path, save_path):
    print(">>> 正在处理路网静态物理特征 (edge.csv)...")
    edge_df = pd.read_csv(edge_csv_path)
    
    speed = normalize(edge_df['speed_kph'].fillna(0).to_numpy())
    travel_time = normalize(edge_df['travel_time'].fillna(0).to_numpy())
    bearing = normalize(edge_df['bearing'].fillna(0).to_numpy())
    length = normalize(edge_df['length'].fillna(0).to_numpy())
    out_degree = normalize(edge_df['out_degree'].fillna(0).to_numpy())
    in_degree = normalize(edge_df['in_degree'].fillna(0).to_numpy())
    lanes = normalize(edge_df['lanes'].fillna(0).to_numpy())
    highway_type = pd.get_dummies(edge_df['highway_type']).to_numpy()
    
    feature_matrix = np.concatenate([
        length[:, np.newaxis], speed[:, np.newaxis], travel_time[:, np.newaxis],
        bearing[:, np.newaxis], out_degree[:, np.newaxis], in_degree[:, np.newaxis], 
        lanes[:, np.newaxis], highway_type
    ], axis=1)
    
    special_tokens = np.zeros((3, feature_matrix.shape[1]))
    feature_matrix = np.vstack([special_tokens, feature_matrix])
    
    torch.save(torch.tensor(feature_matrix, dtype=torch.float32), save_path)
    print(f"✅ 路段特征处理完毕，已保存至 {save_path}")
    return edge_df['length'].fillna(0).to_numpy()

def process_trajectories(traj_csv_path, edge_lengths, save_path, train_index_path, max_samples=None):
    print(">>> 正在加载轨迹数据 (traj.csv)...")
    traj_df = pd.read_csv(traj_csv_path)
    if max_samples:
        traj_df = traj_df.head(max_samples)
        
    train_indices = set(np.load(train_index_path).tolist())
    
    all_lons, all_lats = [], []
    for csv_idx, row in tqdm(enumerate(traj_df.itertuples(index=False)), total=traj_df.shape[0], desc="解析 GPS 极值"):
        if csv_idx not in train_indices:
            continue
        gps_list = robust_parse(row.gps)
        if gps_list and len(gps_list) > 0:
            lons, lats = zip(*gps_list)
            all_lons.extend(lons)
            all_lats.extend(lats)
            
    lon_min, lon_max = min(all_lons), max(all_lons)
    lat_min, lat_max = min(all_lats), max(all_lats)

    processed_trajs = []
    for csv_idx, row in tqdm(enumerate(traj_df.itertuples(index=False)), total=traj_df.shape[0], desc="构建跨模态样本"):
        user_id = row.user_id
        call_type_val = row.call_type
        
        road_list = robust_parse(row.road)
        gps_list = robust_parse(row.gps)
        ptime_list = robust_parse(row.ptime) 
        
        if len(road_list) < 2 or len(ptime_list) != len(road_list):
            continue
            
        road_seq = [edge_id + 3 for edge_id in road_list]
        dist_seq = [edge_lengths[edge_id] if edge_id < len(edge_lengths) else 0 for edge_id in road_list]
        
        delta_t, delta_d, inst_speed, cum_t, cum_d = extract_step_dynamics(ptime_list, dist_seq)
        hour_seq = [datetime.datetime.fromtimestamp(t).hour for t in ptime_list]
        
        gps_seq_norm = []
        for lon, lat in gps_list:
            n_lon = (lon - lon_min) / (lon_max - lon_min + 1e-8)
            n_lat = (lat - lat_min) / (lat_max - lat_min + 1e-8)
            gps_seq_norm.append([n_lon, n_lat])
            
        processed_trajs.append({
            'csv_idx': csv_idx,
            'user_id': user_id,
            'call_type': call_type_val,
            
            'road_seq': np.array(road_seq, dtype=np.int32),
            'delta_t': np.array(delta_t, dtype=np.float32),
            'delta_d': np.array(delta_d, dtype=np.float32),
            'inst_speed': np.array(inst_speed, dtype=np.float32),
            
            'cum_t': np.array(cum_t, dtype=np.float32), 
            'cum_d': np.array(cum_d, dtype=np.float32), 
            'hour_seq': np.array(hour_seq, dtype=np.int32),
            
            # 🌟 核心修改点：保存原始的 Unix 时间戳序列
            'timestamp_seq': np.array(ptime_list, dtype=np.float64),
            
            'gps_seq': np.array(gps_seq_norm, dtype=np.float32) if len(gps_seq_norm) > 0 else np.zeros((0,2), dtype=np.float32)
        })
        
    torch.save(processed_trajs, save_path)
    print(f"🎉 共保存 {len(processed_trajs)} 条双轨对齐轨迹。")

if __name__ == '__main__':
    EDGE_CSV = "data/green/rn/edge.csv"
    TRAJ_CSV = "data/green/traj.csv"
    TRAIN_INDEX = "data/green/train_index.npy"
    OUT_ROAD_FEAT = "data/processed/qformer_road_features.pt"
    OUT_TRAJ_DATA = "data/processed/qformer_trajectories.pt"
    
    os.makedirs(os.path.dirname(OUT_ROAD_FEAT), exist_ok=True)
    edge_lengths = process_road_features(EDGE_CSV, OUT_ROAD_FEAT)
    process_trajectories(TRAJ_CSV, edge_lengths, OUT_TRAJ_DATA, TRAIN_INDEX, max_samples=None)