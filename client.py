from opacus.schedulers import noise_scheduler
from torch import nn, optim
import torch
from torch.utils.data import DataLoader, Subset
import cnn

from cnn import Net
import copy

from opacus import PrivacyEngine, data_loader


class Client:
    """联邦学习客户端类"""
    
    def __init__(self, client_id, train_dataset, iterations=100, batch_size=8, lr=0.01, model = 'cnn', dp = False, **kwargs):
        # 初始化客户端
        self.client_id = client_id  # 客户端ID
        self.train_dataset = train_dataset # 训练数据集（该客户端的数据子集）
        self.iterations = iterations  # 本地迭代次数（SGD更新次数）
        self.batch_size = batch_size # 批次大小
        self.lr = lr # 学习率
        self.model = model
        self.dp = dp
        
        # 初始化 epsilon 属性（默认值，供 PFA 算法使用）
        self.epsilon = 1.0  # 默认隐私预算
        
        dp_params_keys = ['TARGET_EPSILON', 'TARGET_DELTA', 'MAX_GRAD_NORM', 'NOISE_MULTIPLIER']
        if all(key in kwargs for key in dp_params_keys):
            self.dp_enabled = True
            self.target_epsilon = kwargs['TARGET_EPSILON']  # 保存目标隐私预算
            self.epsilon = kwargs['TARGET_EPSILON']  # 为 PFA 算法提供 epsilon 属性
            self.target_delta = kwargs['TARGET_DELTA']
            self.max_grad_norm = kwargs['MAX_GRAD_NORM']
            self.noise_multiplier = kwargs['NOISE_MULTIPLIER']
            self.privacy_engine = PrivacyEngine()   # 在初始化时创建一次 PrivacyEngine

        
        if model=='cnn':
            # 创建本地模型
            self.model = cnn.Net()
            
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last = True  #丢弃最后一个不完整的批次，确保每个批次大小相同
        )

        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 打印客户端创建信息（包括隐私预算）
        if dp and hasattr(self, 'target_epsilon'):
            print(f"  客户端 {self.client_id}: 隐私预算 ε = {self.target_epsilon:.2f}")
    
    def set_model_weights(self, weights):
        # 设置模型参数（从服务器接收）
        self.model.load_state_dict(weights)

    def local_train(self):
        if self.dp:
            return self.local_train_dp()
        else:
            return self.local_train_nodp()
    
    def local_train_nodp(self):
        # 非dp本地训练
        print(f"  [Client {self.client_id}] 开始本地训练，数据量: {len(self.train_dataset)}")

        model = self.model

        #以下内容是原本cnn的 def train_model(model, train_loader, epochs, lr, device='cpu'):
        model.to(self.device)
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=self.lr)
        train_loader = self.train_loader
        total_loss = 0.0
        num_batches = 0

        # for epoch in range(self.epochs):
        #     epoch_loss = 0.0
        #     for batch_idx, (data, target) in enumerate(train_loader):
        #         data, target = data.to(self.device), target.to(self.device)
                
        #         optimizer.zero_grad()# 清零梯度
                
        #         output = model(data)# 前向传播
                
        #         loss = criterion(output, target)# 计算损失
                
        #         loss.backward()# 反向传播
                
        #         optimizer.step()# 更新参数
                
        #         epoch_loss += loss.item()
        #         num_batches += 1
            
        #     total_loss += epoch_loss

        iteration = 0
        
        # 循环直到达到指定的迭代次数
        while iteration < self.iterations:
            for batch_idx, (data, target) in enumerate(train_loader):
                if iteration >= self.iterations:
                    break
                
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()# 清零梯度
                
                output = model(data)# 前向传播
                
                loss = criterion(output, target)# 计算损失
                
                loss.backward()# 反向传播
                
                optimizer.step()# 更新参数
                
                total_loss += loss.item()
                num_batches += 1
                iteration += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0

        weights = copy.deepcopy(model.state_dict()) 

        num_samples = len(self.train_dataset)
        
        print(f"  [Client {self.client_id}] 本地训练完成，平均损失: {avg_loss:.4f}")
        
        return self.model.state_dict(), weights, num_samples, avg_loss
     
        # # 调用训练函数
        # weights, avg_loss = cnn.train_model(
        #     self.model,
        #     self.train_loader,
        #     self.epochs,
        #     self.lr,
        #     self.device
        # )

    def local_train_dp(self):
        # 检查DP参数是否已设置
        if not hasattr(self, 'target_delta') or not hasattr(self, 'max_grad_norm') or not hasattr(self, 'noise_multiplier'):
            raise ValueError("DP参数未设置！请在创建Client时传入 TARGET_DELTA, MAX_GRAD_NORM, NOISE_MULTIPLIER")

        # dp本地训练
        print(f"  [Client {self.client_id}] 开始本地dp训练，数据量: {len(self.train_dataset)}")

        # ⚠️ 重要：每次训练都创建一个新的模型实例，避免 Opacus 重复包装错误
        # 创建新模型并加载当前权重
        model = Net()
        model.load_state_dict(self.model.state_dict())

        #以下内容是原本cnn的 def train_model(model, train_loader, epochs, lr, device='cpu'):
        model.to(self.device)
        model.train()

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)

        model, optimizer, train_loader = self.privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=self.train_loader,
            noise_multiplier=self.noise_multiplier,       # 噪声乘数
            max_grad_norm=self.max_grad_norm,          # 梯度裁剪阈值
        )

        total_loss = 0.0
        num_batches = 0

        iteration = 0
        
        # 循环直到达到指定的迭代次数
        while iteration < self.iterations:
            for batch_idx, (data, target) in enumerate(train_loader):
                if iteration >= self.iterations:
                    break
                
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()# 清零梯度
                
                output = model(data)# 前向传播
                
                loss = criterion(output, target)# 计算损失
                
                loss.backward()# 反向传播
                
                optimizer.step()# 更新参数  # ✨ Opacus 自动处理梯度裁剪和噪声！
                
                total_loss += loss.item()
                num_batches += 1
                iteration += 1
                
                # 每 20 次迭代打印一次进度
                if iteration % 20 == 0 or iteration == self.iterations:
                    epsilon = self.privacy_engine.get_epsilon(delta=self.target_delta)
                    print(f"  [Client {self.client_id}] Iteration {iteration}/{self.iterations}, ε = {epsilon:.2f}")
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0

        # ⚠️ 重要：Opacus 包装后的模型，需要访问 _module 获取原始模型的权重
        weights = copy.deepcopy(model._module.state_dict())
        
        # 更新 self.model 为训练后的权重（用于下一轮）
        self.model.load_state_dict(weights)

        num_samples = len(self.train_dataset)
        
        print(f"  [Client {self.client_id}] 本地DP训练完成，平均损失: {avg_loss:.4f}")
        
        return self.model.state_dict(), weights, num_samples, avg_loss        
        
    
    def get_data_size(self):
        """
        获取客户端数据量
        
        Returns:
            int: 数据样本数
        """
        return len(self.train_dataset)
