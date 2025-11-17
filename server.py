import random
import copy
import torch
import cnn
import projected


class Server:
    """联邦学习服务器类"""
    def __init__(self, global_model, client_list, num_rounds, frac_clients, method, dp):
        #初始化服务器
        self.global_model = global_model #全局模型
        self.clients = client_list #所有客户端实例列表
        self.num_rounds = num_rounds # 全局通信轮数
        self.frac = frac_clients #每轮参与客户端的比例（0-1之间）
        self.method = method
        self.dp = dp
        
        # 记录训练历史
        self.train_history = {
            'round': [],
            'accuracy': [],
            'loss': []
        }

    def state_to_vec(self,state_dict):
        # 工具函数
        # 直接按 key 顺序把所有参数 flatten 再 cat
        flats = [param.view(-1) for param in state_dict.values()]
        return torch.cat(flats)

    def get_update_vec(self, local_state, global_state):
        local_vec = self.state_to_vec(local_state)
        global_vec = self.state_to_vec(global_state)
        return local_vec - global_vec
    
    def vec_to_state(self, vec, template_state):
        # 工具函数
        # 按 template_state 的形状把 vec 切回去
        new_state = {}
        pointer = 0
        for key, param in template_state.items():
            numel = param.numel()
            new_param = vec[pointer: pointer + numel].view_as(param)
            new_state[key] = new_param
            pointer += numel
        return new_state
    
    
    def select_clients(self):
        # 从所有客户端中选择一个子集参与本轮训练
    
        num_selected = max(1, int(len(self.clients) * self.frac))
        selected = random.sample(self.clients, num_selected)
        print(f"\n[服务器] 本轮选择了 {num_selected}/{len(self.clients)} 个客户端")
        return selected
    
    def send_model(self, selected_clients):
        # 给每个选中的客户端发送当前全局模型参数，
        # copy.deepcopy(model.state_dict())
        global_weights = copy.deepcopy(self.global_model.state_dict())
        # global_weights = cnn.get_model_weights(self.global_model)   #大改
        for client in selected_clients:
            # client.set_model_weights(copy.deepcopy(global_weights))
            client.set_model_weights(copy.deepcopy(global_weights))
    
    def fedavg(self, client_weights_list, client_sizes):
        """
        FedAvg 聚合算法：根据数据量加权平均所有客户端模型参数
        
        Args:
            client_weights_list: 客户端模型参数列表
            client_sizes: 客户端数据量列表
            
        Returns:
            dict: 聚合后的全局模型参数
        """
        # 计算总数据量
        total_size = sum(client_sizes)
        
        # 初始化聚合后的参数（使用第一个客户端的参数结构）
        aggregated_weights = copy.deepcopy(client_weights_list[0])
        
        # 将所有参数初始化为0
        for key in aggregated_weights.keys():
            aggregated_weights[key] = torch.zeros_like(aggregated_weights[key])
        
        # 加权平均
        for client_weights, client_size in zip(client_weights_list, client_sizes):
            weight = client_size / total_size
            for key in aggregated_weights.keys():
                aggregated_weights[key] += client_weights[key] * weight
        
        return aggregated_weights


    
    def train(self, test_loader):
        
        print(f"总通信轮数: {self.num_rounds}")
        print(f"客户端总数: {len(self.clients)}")
        print(f"每轮参与比例: {self.frac * 100:.0f}%")
        
        for round_idx in range(self.num_rounds):
            print(f"\n{'='*80}")
            print(f"通信轮次 {round_idx + 1}/{self.num_rounds}")
            
            # 1. 选择客户端
            selected_clients = self.select_clients()
            
            # 2. 发送全局模型参数给选中的客户端
            print(f"[服务器] 发送全局模型参数给选中的客户端...") 
            self.send_model(selected_clients)
            
            # 3. 收集客户端训练结果
            client_weights_list = []
            client_sizes = []
            total_loss = 0.0
            updates = []
            print(f"[服务器] 等待客户端本地训练...")
            for client in selected_clients:
                # 客户端本地训练
                
                local_state, weights, num_samples, avg_loss = client.local_train()

                client_weights_list.append(weights)
                client_sizes.append(num_samples)
                total_loss += avg_loss * num_samples

                update_vec = self.get_update_vec(local_state, self.global_model.state_dict()) # 为了计算差值
                updates.append(update_vec)

            # 计算平均损失
            avg_round_loss = total_loss / sum(client_sizes)
            
            # 4. 三选一 挑选方法进行参数处理
            if self.method == 1:
                print(f"[服务器] 开始聚合 {len(selected_clients)} 个客户端的模型参数...")
                aggregated_weights = self.fedavg(client_weights_list, client_sizes)

            
            elif self.method == 2:
                # WeiAvg 方法尚未实现，退化为 FedAvg
                print(f"[服务器] ⚠️  WeiAvg 方法尚未实现，本轮使用 FedAvg 代替...")
                aggregated_weights = self.fedavg(client_weights_list, client_sizes)

            elif self.method == 3:
                print(f"[服务器] 使用 PFA（投影式联邦平均）聚合 {len(selected_clients)} 个客户端的更新...")
                
                updates_tensor = torch.stack(updates)

                # 收集本轮参与客户端的 epsilon 隐私预算
                # 为了后续 torch 运算必须转换为 torch.Tensor
                epsilons = torch.tensor([client.epsilon for client in selected_clients], dtype=updates_tensor.dtype, device=updates_tensor.device)   # [K]

                # 调用 projected.py 里的 PFA 实现，得到聚合后的 Δx̄（向量）
                # 默认投影维度为1维
                delta_global = projected.pfa_from_updates(updates=updates_tensor, epsilons=epsilons, k = 1)

                # 用 Δx̄ 更新全局模型参数
                global_state = self.global_model.state_dict()
                global_vec = self.state_to_vec(global_state)
                new_global_vec = global_vec + delta_global
                aggregated_weights = self.vec_to_state(new_global_vec, global_state)
        

            # 5. 更新全局模型
            # model.load_state_dict(weights) #weights: 参数字典
            # cnn.set_model_weights(self.global_model, aggregated_weights)
            self.global_model.load_state_dict(aggregated_weights)
            print(f"[服务器] 全局模型已更新")
            
            
            # 6. 在测试集上评估全局模型
            print(f"[服务器] 评估全局模型...")
            accuracy, test_loss = cnn.test_model(self.global_model, test_loader)
            
            # 记录历史
            self.train_history['round'].append(round_idx + 1)
            self.train_history['accuracy'].append(accuracy)
            self.train_history['loss'].append(test_loss)
            
            # 打印结果
            print(f"\n{'*'*80}")
            print(f"第 {round_idx + 1} 轮结果:")
            print(f"  训练损失: {avg_round_loss:.4f}")
            print(f"  测试准确率: {accuracy:.2f}%")
            print(f"  测试损失: {test_loss:.4f}")
            print(f"{'*'*80}")
        
        print(f"\n{'='*80}")
        print("联邦学习训练完成！")
        print(f"{'='*80}")
        print(f"最终测试准确率: {self.train_history['accuracy'][-1]:.2f}%")
        print(f"最终测试损失: {self.train_history['loss'][-1]:.4f}")
        print(f"{'='*80}\n")
    
    def get_global_model(self):
        """
        获取全局模型
        """
        return self.global_model
    
    def save_model(self, filepath):
        """
        保存全局模型
        """
        torch.save(self.global_model.state_dict(), filepath)
        print(f"全局模型已保存到: {filepath}")
