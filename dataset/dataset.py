import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

def robust_to_tensor(data, dtype):
    if isinstance(data, torch.Tensor):
        return data.to(dtype)
    elif isinstance(data, np.ndarray):
        return torch.from_numpy(data).to(dtype)
    else:
        return torch.tensor(data, dtype=dtype)

class CrossModalTrajectoryDataset(Dataset):
    def __init__(self, data_path, index_npy_path=None):
        full_data = torch.load(data_path, weights_only=False)
        if index_npy_path is not None:
            target_indices = set(np.load(index_npy_path).tolist())
            self.data = [item for item in full_data if item.get('csv_idx', -1) in target_indices]
        else:
            self.data = full_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'csv_idx': item.get('csv_idx', -1),
            'call_type': item.get('call_type', 0), 
            'road_seq': robust_to_tensor(item['road_seq'], torch.long),
            'delta_t': robust_to_tensor(item['delta_t'], torch.float32),
            'delta_d': robust_to_tensor(item['delta_d'], torch.float32),
            'inst_speed': robust_to_tensor(item['inst_speed'], torch.float32),
            'cum_t': robust_to_tensor(item['cum_t'], torch.float32),
            'cum_d': robust_to_tensor(item['cum_d'], torch.float32),
            'hour_seq': robust_to_tensor(item['hour_seq'], torch.long),
            'gps_seq': robust_to_tensor(item['gps_seq'], torch.float32), 
        }

def collate_fn_cross_modal(batch):
    road_seqs = [item['road_seq'] for item in batch]
    delta_ts = [item['delta_t'] for item in batch]
    delta_ds = [item['delta_d'] for item in batch]
    inst_speeds = [item['inst_speed'] for item in batch]
    cum_ts = [item['cum_t'] for item in batch]
    cum_ds = [item['cum_d'] for item in batch]
    hour_seqs = [item['hour_seq'] for item in batch]
    gps_seqs = [item['gps_seq'] for item in batch]
    
    labels = torch.tensor([item['call_type'] for item in batch], dtype=torch.long)
    road_lens = torch.tensor([len(seq) for seq in road_seqs])
    gps_lens = torch.tensor([len(seq) for seq in gps_seqs])

    # 离散路网与物理量对齐
    road_seqs_padded = pad_sequence(road_seqs, batch_first=True, padding_value=0)
    delta_ts_padded = pad_sequence(delta_ts, batch_first=True, padding_value=0.0)
    delta_ds_padded = pad_sequence(delta_ds, batch_first=True, padding_value=0.0)
    inst_speeds_padded = pad_sequence(inst_speeds, batch_first=True, padding_value=0.0)
    cum_ts_padded = pad_sequence(cum_ts, batch_first=True, padding_value=0.0)
    cum_ds_padded = pad_sequence(cum_ds, batch_first=True, padding_value=0.0)
    hour_seqs_padded = pad_sequence(hour_seqs, batch_first=True, padding_value=0)
    
    # 连续二维 GPS 对齐
    gps_seqs_padded = pad_sequence(gps_seqs, batch_first=True, padding_value=0.0)
    
    max_road_len = road_seqs_padded.size(1)
    road_pad_mask = torch.arange(max_road_len).expand(len(road_lens), max_road_len) >= road_lens.unsqueeze(1)
    max_gps_len = gps_seqs_padded.size(1)
    gps_pad_mask = torch.arange(max_gps_len).expand(len(gps_lens), max_gps_len) >= gps_lens.unsqueeze(1)

    return {
        'road_seq': road_seqs_padded,
        'delta_t': delta_ts_padded,
        'delta_d': delta_ds_padded,
        'inst_speed': inst_speeds_padded,
        'cum_t': cum_ts_padded,
        'cum_d': cum_ds_padded,
        'hour_seq': hour_seqs_padded,
        'road_pad_mask': road_pad_mask,
        'gps_seq': gps_seqs_padded,
        'gps_pad_mask': gps_pad_mask,
        'labels': labels
    }

def get_green_dataloader(data_path, split_type, batch_size=128, num_workers=4):
    index_path_map = {
        'train': 'data/green/train_index.npy',
        'eval':  'data/green/eval_index.npy',
        'test':  'data/green/test_index.npy'
    }
    npy_path = index_path_map[split_type]
    dataset = CrossModalTrajectoryDataset(data_path, index_npy_path=npy_path)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=(split_type == 'train'), 
        collate_fn=collate_fn_cross_modal, num_workers=num_workers,
        pin_memory=True, persistent_workers=True if num_workers > 0 else False
    )
    return loader