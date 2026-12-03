import torch

weight_path = r'output/checkpoints/train/bat/rgbt_79.0/BATrack_ep0024.pth.tar'
weights = torch.load(weight_path, map_location=torch.device('cpu'))

def count_parameters(weights):
    """统计参数量"""
    if 'net' in weights:
        params = weights['net']
    else:
        params = weights
    
    total_params = sum(p.numel() for p in params.values() if isinstance(p, torch.Tensor))
    trainable_params = sum(p.numel() for p in params.values() if isinstance(p, torch.Tensor) and p.requires_grad)
    
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"冻结参数: {total_params - trainable_params:,}")

count_parameters(weights)

if 'net' in weights:
    print("\n===== 参数详情 =====")
    for name, param in weights['net'].items():
        if isinstance(param, torch.Tensor):
            print(f"{name}: {param.shape} (可训练: {param.requires_grad})")
