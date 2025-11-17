
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import copy


class Net(nn.Module):
    """CNN 模型定义"""
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 64*7*7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def get_model_weights(model):
    # 获取当前模型参数
    return copy.deepcopy(model.state_dict())


def set_model_weights(model, weights):
    # 如果已有模型参数，那么就设置模型参数
    model.load_state_dict(weights) #weights: 参数字典


# def train_model(model, train_loader, epochs, lr, device='cpu'):
#     """
#     训练模型（本地训练）        
#     Returns:
#         dict: 训练后的模型参数
#         float: 平均损失
#     """
#     model.to(device)
#     model.train()
    
#     criterion = nn.CrossEntropyLoss()
#     optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    
#     total_loss = 0.0
#     num_batches = 0
    
#     for epoch in range(epochs):
#         epoch_loss = 0.0
#         for batch_idx, (data, target) in enumerate(train_loader):
#             data, target = data.to(device), target.to(device)
            
#             optimizer.zero_grad()# 清零梯度
            
#             output = model(data)# 前向传播
               
#             loss = criterion(output, target)# 计算损失
            
#             loss.backward()# 反向传播
            
#             optimizer.step()# 更新参数
            
#             epoch_loss += loss.item()
#             num_batches += 1
        
#         total_loss += epoch_loss
    
#     avg_loss = total_loss / num_batches if num_batches > 0 else 0
    
#     return get_model_weights(model), avg_loss



def test_model(model, test_loader, device='cpu'):# 这个函数大改到sever的类下
    """
    测试模型
    
    Args:
        model: PyTorch 模型
        test_loader: 测试数据加载器
        device: 设备
        
    Returns:
        float: 准确率（百分比）
        float: 平均损失
    """
    model.to(device)
    model.eval()
    
    criterion = nn.CrossEntropyLoss()
    
    correct = 0
    total = 0
    test_loss = 0.0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            test_loss += loss.item()
            
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100.0 * correct / total if total > 0 else 0
    avg_loss = test_loss / len(test_loader) if len(test_loader) > 0 else 0
    
    return accuracy, avg_loss
