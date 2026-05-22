# CNN 训练脚本 —— 直接运行，无报错！
import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle

# 固定随机种子
np.random.seed(309)

# ==================== 加载数据集 ====================
train_images_path = r'.\dataset\MNIST\train-images-idx3-ubyte.gz'
train_labels_path = r'.\dataset\MNIST\train-labels-idx1-ubyte.gz'

with gzip.open(train_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 784)

with gzip.open(train_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    train_labs = np.frombuffer(f.read(), dtype=np.uint8)

# 划分验证集
idx = np.random.permutation(np.arange(num))
train_imgs = train_imgs[idx]
train_labs = train_labs[idx]

valid_imgs = train_imgs[:10000]
valid_labs = train_labs[:10000]
train_imgs = train_imgs[10000:]
train_labs = train_labs[10000:]

# 归一化
train_imgs = train_imgs / 255.0
valid_imgs = valid_imgs / 255.0

# ==================== CNN 模型 ====================
model = nn.models.Model_CNN()

# 优化器
optimizer = nn.optimizer.SGD(init_lr=0.01, model=model)

# 学习率调度
scheduler = nn.lr_scheduler.MultiStepLR(
    optimizer=optimizer,
    milestones=[1500, 3000],
    gamma=0.5
)

# 损失函数
loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)

# 训练器
runner = nn.runner.RunnerM(
    model=model,
    optimizer=optimizer,
    metric=nn.metric.accuracy,
    loss_fn=loss_fn,
    scheduler=scheduler
)

# ==================== 开始训练 ====================
runner.train(
    train_set=[train_imgs, train_labs],
    dev_set=[valid_imgs, valid_labs],
    num_epochs=10,
    log_iters=100,
    save_dir="./best_cnn_model"
)

# ==================== 画图 ====================
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(runner.train_loss, label='train loss')
plt.plot(runner.dev_loss, label='val loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(runner.train_scores, label='train acc')
plt.plot(runner.dev_scores, label='val acc')
plt.legend()

plt.show()