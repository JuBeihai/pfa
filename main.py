import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import random

from cnn import Net
from client import Client
from server import Server

import matplotlib.pyplot as plt


def set_seed(seed=42):
    """设置随机种子以保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_clients_iid(train_dataset, num_clients):
    """
    创建客户端（IID数据分布）
    将训练数据均匀随机分配给各个客户端
    train_dataset: 完整的训练数据集
    num_clients: 客户端数量
    list: 客户端数据索引列表
    """
    num_items = len(train_dataset)
    # num_items_per_client = num_items // num_clients
    num_items_per_client = 1200  # 每个客户端固定 1200 个样本
    
    # 随机打乱索引
    all_idxs = list(range(num_items))
    random.shuffle(all_idxs)
    
    # 分配给各个客户端（每个客户端固定 1200 个样本）
    client_idxs = []
    for i in range(num_clients):
        start_idx = i * num_items_per_client
        end_idx = (i + 1) * num_items_per_client
        # 确保不超过数据集大小
        end_idx = min(end_idx, num_items)
        client_idx = all_idxs[start_idx:end_idx]
        client_idxs.append(client_idx)
        print(f"  客户端 {i}: {len(client_idx)} 个样本")  # 调试信息
    
    return client_idxs



def generate_mixed_gaussian(num: int, Gauss_pub_mean: float, Gauss_pub_var: float, Gauss_pri_mean: float, Gauss_pri_var: float):
    """
    生成混合高斯分布的隐私预算
    
    Args:
        num: 客户端总数
        Gauss_pub_mean: 公共客户端的均值（弱隐私）
        Gauss_pub_var: 公共客户端的方差
        Gauss_pri_mean: 私有客户端的均值（强隐私）
        Gauss_pri_var: 私有客户端的方差
    
    Returns:
        np.ndarray: 每个客户端的 epsilon 值
    """
    ratio = 8   # 定义 私有客户端：公共客户端 = 9:1
    num_pri = num * ratio // 10
    num_pub = num - num_pri

    # 生成高斯分布的 epsilon 值
    pub_data = np.random.normal(loc=Gauss_pub_mean, scale=np.sqrt(Gauss_pub_var), size=num_pub)
    pri_data = np.random.normal(loc=Gauss_pri_mean, scale=np.sqrt(Gauss_pri_var), size=num_pri)

    # 合并数据
    data = np.concatenate([pub_data, pri_data])
    
    # 确保所有 epsilon 值都是正数且在合理范围内
    data = np.clip(data, 0.05, 15.0)  # 限制在 [0.05, 15.0] 范围内
    
    return data


def main():    
    # 联邦学习参数
    NUM_CLIENTS = 10              # 客户端总数
    NUM_ROUNDS = 100               # 全局通信轮数
    FRAC_CLIENTS = 0.8            # 每轮参与的客户端比例

    # 是否使用DP差分隐私进行训练
    DP = True       # 使用差分隐私训练
    Gauss = True    # 异构差分隐私预算使用高斯分布
    METHOD = 3      # 选择训练方式： 1 为 FedAvg 联邦平均算法； 2 为 WeiAvg 加权平均算法； 3 为 PFA 投影平均算法
                    # 投影维度为1维， 可在 projected.py 修改
    
    # 客户端训练参数
    LOCAL_ITERATIONS = 100        # 客户端本地迭代次数（SGD更新次数）
    BATCH_SIZE = 8                # 批次大小
    LEARNING_RATE = 0.01          # 学习率
    
    # 数据集和数据分布
    DATASET = 'mnist'
    DATA_DISTRIBUTION = 'iid'     # 'iid' 或 'non_iid'  独立同分布，非独立同分布


    # 隐私参数
    TARGET_EPSILON = 3.0        # 隐私预算（推荐: 1-10）
    TARGET_DELTA = 1e-5         # 失败概率（通常设为 1/训练集大小）
    MAX_GRAD_NORM = 1.0         # 梯度裁剪阈值
    NOISE_MULTIPLIER = 1.1      # 噪声乘数

    # 异构差分隐私 高斯混合分布  pri/pub = 9/1
    Gauss_pri_mean = 3.0    # 私有客户端均值
    Gauss_pri_var = 0.01    # 私有客户端方差（标准差 = 0.5）
    Gauss_pub_mean = 10.0    # 公共客户端均值
    Gauss_pub_var = 0.1     # 公共客户端方差（标准差 = 1.41）
    
    # 其他
    RANDOM_SEED = 42  #随机种子设置为42

    print(f"配置参数:")
    print(f"  客户端数量: {NUM_CLIENTS}")
    print(f"  通信轮数: {NUM_ROUNDS}")
    print(f"  每轮参与比例: {FRAC_CLIENTS * 100:.0f}%")
    print(f"  本地迭代次数: {LOCAL_ITERATIONS}")
    print(f"  批次大小: {BATCH_SIZE}")
    print(f"  学习率: {LEARNING_RATE}")
    print(f"  数据集: {DATASET.upper()}")
    print(f"  数据分布: {DATA_DISTRIBUTION.upper()}")
    print(f"  差分隐私: {'是' if DP else '否'}")
    if DP:
        if Gauss == False: print(f"    - 目标 ε: {TARGET_EPSILON}")
        print(f"    - 目标 δ: {TARGET_DELTA}")
        print(f"    - 梯度裁剪: {MAX_GRAD_NORM}")
        print(f"    - 噪声乘数: {NOISE_MULTIPLIER}")
    if METHOD==1 :
        print(f"使用FedAvg 联邦平均算法")
    elif METHOD==2:
        print(f"使用WeiAvg 加权平均算法")
    elif METHOD==3:
        print(f"使用PFA 投影平均算法")
    
    
    # 设置随机种子
    set_seed(RANDOM_SEED)
    
    # 加载数据
    
    print("\n加载 MNIST 数据集...")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])  #这一步是干啥的？？？？
    
    train_dataset = datasets.MNIST(root='../data', train=True, download=True, transform=transform) #设置训练的数据集
    
    test_dataset = datasets.MNIST(root='../data', train=False, download=True, transform=transform) #设置测试集
    
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False) #设置测试集的loader    

    # 数据分配给客户端 
    if DATA_DISTRIBUTION == 'iid':
        client_idxs = create_clients_iid(train_dataset, NUM_CLIENTS)
    
    # # 打印每个客户端的数据量
    # for i, idxs in enumerate(client_idxs):
    #     print(f"  客户端 {i}: {len(idxs)} 个样本")
    
    # 创建客户端 !!!!!!!!!!!!这一步很重要
    print(f"\n创建 {NUM_CLIENTS} 个客户端...")

    # 生成隐私预算
    if DP and Gauss:
        # 异构隐私预算：使用高斯混合分布
        data = generate_mixed_gaussian(NUM_CLIENTS, Gauss_pub_mean, Gauss_pub_var, Gauss_pri_mean, Gauss_pri_var)
        print(f"使用异构差分隐私预算")
    else:
        # 同构隐私预算：所有客户端使用相同的 epsilon
        data = [TARGET_EPSILON] * NUM_CLIENTS

    clients = []
    for i in range(NUM_CLIENTS):
        client_dataset = Subset(train_dataset, client_idxs[i])  # 创建该客户端的数据子集

        client_base_args = {
            'train_dataset' : client_dataset,
            'iterations' : LOCAL_ITERATIONS,
            'batch_size' : BATCH_SIZE,
            'lr' : LEARNING_RATE,
            'dp' : DP,
        }

        if DP:
            dp_params = {
                'TARGET_EPSILON': float(data[i]),  # 使用预先生成的隐私预算
                'TARGET_DELTA': TARGET_DELTA,
                'MAX_GRAD_NORM': MAX_GRAD_NORM,
                'NOISE_MULTIPLIER': NOISE_MULTIPLIER
            }
            client_base_args.update(dp_params)
        
        # 创建客户端
        client = Client(client_id=i, **client_base_args)
        clients.append(client)
        # print(f"客户端的隐私预算为{client.target_epsilon}")
    
    print(f"\n成功创建 {len(clients)} 个客户端")
    
    # 创建全局模型
    print("\n初始化全局模型...")
    global_model = Net()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    global_model.to(device)
    print(f"设备: {device}")
    
    # 创建服务器
    print("\n创建联邦学习服务器...")
    server = Server(
        global_model=global_model,
        client_list=clients,
        num_rounds=NUM_ROUNDS,
        frac_clients=FRAC_CLIENTS,
        method=METHOD,
        dp = DP
    )
    
    # 开始训练 
    
    server.train(test_loader)

    # 绘制准确率随通信轮次变化的折线图
    rounds = server.train_history['round']
    accuracies = server.train_history['accuracy']

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, accuracies)
    plt.xlabel("Communication Rounds")
    plt.ylabel("Accuracy (%)")
    plt.title("Federated Learning Training Curve (Accuracy vs Rounds)")
    plt.grid(True)

    # 保存图片
    plt.savefig("accuracy_curve.png", dpi=300)
    print("📈 精度曲线已保存：accuracy_curve.png")

    plt.show()

    
    # 保存模型 
    
    print("\n保存全局模型...")
    server.save_model('federated_model.pth')
    
    # 训练历史 
    
    print("\n训练历史:")
    print(f"{'轮次':<10}{'准确率 (%)':<15}{'损失':<15}")
    for r, acc, loss in zip(
        server.train_history['round'],
        server.train_history['accuracy'],
        server.train_history['loss']
    ):
        print(f"{r:<10}{acc:<15.2f}{loss:<15.4f}")
    print("-" * 80)
    
    print("\n✅ 联邦学习完成！")


if __name__ == '__main__':
    main()

