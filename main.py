import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights
from torchvision.models.segmentation.deeplabv3 import DeepLabHead
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import logging

# 设置日志以替代verbose输出
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger()

# 设置随机种子以保证结果可复现
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

# 检查是否有可用的设备
if torch.backends.mps.is_available():
    device = torch.device('mps')
elif torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print(f"使用设备: {device}")

# ATR数据集的人体部分类别
ATR_CLASSES = [
    'Background', 'Hat', 'Hair', 'Upper-clothes', 'Skirt', 'Pants',
    'Dress', 'Belt', 'Left-arm', 'Right-arm', 'Left-hand', 'Right-hand',
    'Left-leg', 'Right-leg', 'Left-foot', 'Right-foot', 'Face', 'Bag', 'Shoes'
]
NUM_CLASSES = len(ATR_CLASSES)


# 适配ATR数据集的数据加载器
class ATRDataset(Dataset):
    def __init__(self, root_dir, split='train', image_transform=None, mask_transform=None):
        """
        初始化ATR数据集加载器
        root_dir: ATR数据集根目录
        split: 'train'或'val'
        image_transform: 图像转换函数
        mask_transform: 掩码转换函数（与图像转换区分开）
        """
        self.root_dir = root_dir
        self.split = split
        self.image_transform = image_transform
        self.mask_transform = mask_transform

        # 定义图像和标注路径
        self.image_dir = os.path.join(root_dir, 'humanparsing', 'JPEGImages')
        self.mask_dir = os.path.join(root_dir, 'humanparsing', 'SegmentationClassAug')

        # 获取所有图像文件名
        self.images = [f for f in os.listdir(self.image_dir) if f.endswith(('.jpg', '.png'))]

        # 简单划分训练集和验证集，按8:2比例划分
        num_train = int(0.8 * len(self.images))
        if split == 'train':
            self.images = self.images[:num_train]
        else:
            self.images = self.images[num_train:]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # 处理掩码文件名（确保正确匹配，有些掩码可能是.png格式）
        base_name = os.path.splitext(img_name)[0]
        mask_path = os.path.join(self.mask_dir, f"{base_name}.png")

        # 检查掩码文件是否存在
        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"掩码文件不存在: {mask_path}")

        # 加载图像和掩码
        try:
            image = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')  # ATR掩码是单通道8位图像
        except Exception as e:
            raise IOError(f"加载图像或掩码失败: {str(e)}")

        # 训练时的数据增强
        if self.split == 'train':
            # 随机水平翻转
            if random.random() > 0.5:
                image = transforms.functional.hflip(image)
                mask = transforms.functional.hflip(mask)

            # 随机亮度和对比度调整（仅应用于图像）
            if random.random() > 0.5:
                brightness_factor = random.uniform(0.3, 1.5)
                image = transforms.functional.adjust_brightness(image, brightness_factor)

            if random.random() > 0.5:
                contrast_factor = random.uniform(0.3, 1.5)
                image = transforms.functional.adjust_contrast(image, contrast_factor)

        # 应用转换（分别处理图像和掩码）
        if self.image_transform:
            image = self.image_transform(image)

        if self.mask_transform:
            mask = self.mask_transform(mask)
            mask = mask.squeeze().long()  # 确保掩码是长整数类型

        return image, mask


# 创建适应ATR数据集的DeepLabV3+模型
def create_deeplabv3_model(num_classes):
    model = models.segmentation.deeplabv3_resnet101(
        weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    )

    # 修改分类头以适应ATR数据集的类别数量
    model.classifier = DeepLabHead(2048, num_classes)

    # 解冻最后几个ResNet块进行微调
    for param in list(model.backbone.parameters())[-10:]:
        param.requires_grad = True

    return model


# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=30):
    model.to(device)
    best_val_loss = float('inf')

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        # 使用tqdm显示训练进度
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} - Training')
        for images, masks in train_pbar:
            images = images.to(device)
            masks = masks.to(device)

            # 清零梯度
            optimizer.zero_grad()

            # 前向传播
            outputs = model(images)['out']
            loss = criterion(outputs, masks)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            train_pbar.set_postfix(loss=loss.item())

        # 计算训练集平均损失
        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        # 在验证集上评估
        model.eval()
        val_running_loss = 0.0

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{num_epochs} - Validation')
            for images, masks in val_pbar:
                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)['out']
                loss = criterion(outputs, masks)

                val_running_loss += loss.item() * images.size(0)
                val_pbar.set_postfix(loss=loss.item())

        # 计算验证集平均损失
        epoch_val_loss = val_running_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)

        # 学习率调度
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(epoch_val_loss)
        new_lr = optimizer.param_groups[0]['lr']

        # 如果学习率变化，输出日志
        if old_lr != new_lr:
            logger.info(f"学习率从 {old_lr:.6f} 调整为 {new_lr:.6f}")

        print(f'Epoch {epoch + 1}/{num_epochs}')
        print(f'Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}')
        print(f'当前学习率: {new_lr:.6f}')

        # 保存表现最好的模型
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), 'best_deeplabv3_atr.pth')
            print('保存最佳模型...')

    # 绘制训练和验证损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练和验证损失曲线 (ATR数据集)')
    plt.legend()
    plt.savefig('atr_loss_curve.png')
    plt.close()

    return model


# 预测和可视化函数
def predict_image(model, image_path, transform):
    model.to(device)
    model.eval()

    image = Image.open(image_path).convert('RGB')

    # 预处理图像
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)['out']

    # 获取预测结果
    predicted_mask = torch.argmax(output.squeeze(), dim=0).cpu().numpy()

    return image, predicted_mask


def visualize_prediction(image, mask, predicted_mask, class_names, save_path=None):
    # 生成不同的颜色用于可视化
    colors = plt.cm.tab20(np.linspace(0, 1, len(class_names)))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(image)
    axes[0].set_title('原始图像')
    axes[0].axis('off')

    # 可视化真实掩码
    mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.float32)
    for i in range(len(class_names)):
        mask_rgb[mask == i] = colors[i, :3]
    axes[1].imshow(mask_rgb)
    axes[1].set_title('真实掩码')
    axes[1].axis('off')

    # 可视化预测掩码
    pred_rgb = np.zeros((predicted_mask.shape[0], predicted_mask.shape[1], 3), dtype=np.float32)
    for i in range(len(class_names)):
        pred_rgb[predicted_mask == i] = colors[i, :3]
    axes[2].imshow(pred_rgb)
    axes[2].set_title('预测掩码')
    axes[2].axis('off')

    # 创建颜色条作为图例
    cmap = plt.cm.tab20
    bounds = np.arange(len(class_names) + 1)
    norm = plt.Normalize(bounds.min(), bounds.max())
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    cbar = fig.colorbar(sm, ax=axes, ticks=bounds + 0.5, shrink=0.8)
    cbar.set_ticklabels(class_names, rotation=90, va='center')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


# 主函数
def main():
    # ATR数据集路径 (请根据实际情况修改)
    atr_root_dir = '/Users/liujingmin/Desktop/project/Human-Part-Segmentation/data/atr'  # 修改为你的ATR数据集根目录

    # 检查数据集路径是否存在
    required_dirs = [
        os.path.join(atr_root_dir, 'humanparsing', 'JPEGImages'),
        os.path.join(atr_root_dir, 'humanparsing', 'SegmentationClassAug')
    ]

    for path in required_dirs:
        if not os.path.exists(path):
            print(f"错误: 数据集路径 {path} 不存在!")
            print("请修改代码中的数据集路径或正确放置ATR数据集。")
            return

    # 分别定义图像和掩码的转换 - 核心修复点
    # 图像转换（包含标准化）
    image_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 掩码转换（不包含标准化，只做尺寸调整和转为张量）
    mask_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    # 创建数据集和数据加载器
    train_dataset = ATRDataset(
        root_dir=atr_root_dir,
        split='train',
        image_transform=image_transform,
        mask_transform=mask_transform
    )
    val_dataset = ATRDataset(
        root_dir=atr_root_dir,
        split='val',
        image_transform=image_transform,
        mask_transform=mask_transform
    )

    # 根据硬件调整batch_size，M1/M2芯片建议从较小的batch_size开始
    batch_size = 2 if device.type == 'mps' else 4
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if os.cpu_count() > 2 else 0,  # 减少worker数量避免MPS设备出错
        pin_memory=False  # MPS设备不支持pin_memory
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=1 if os.cpu_count() > 1 else 0,
        pin_memory=False
    )

    print(f"训练集大小: {len(train_dataset)} 样本")
    print(f"验证集大小: {len(val_dataset)} 样本")

    # 创建模型
    model = create_deeplabv3_model(NUM_CLASSES)

    # 定义损失函数和优化器
    class_weights = torch.ones(NUM_CLASSES).to(device)
    class_weights[0] = 0.5  # 背景类可能占比较大，降低权重
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # 训练模型
    print("开始训练模型...")
    trained_model = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=30
    )

    # 加载最佳模型权重
    trained_model.load_state_dict(torch.load('best_deeplabv3_atr.pth'))

    # 在验证集上随机选择几张图片进行预测并可视化
    print("可视化预测结果...")
    sample_indices = random.sample(range(len(val_dataset)), 5)

    for i, idx in enumerate(sample_indices):
        img_name = val_dataset.images[idx]
        base_name = os.path.splitext(img_name)[0]
        image_path = os.path.join(val_dataset.image_dir, img_name)
        mask_path = os.path.join(val_dataset.mask_dir, f"{base_name}.png")

        # 获取原始图像和掩码
        original_image = Image.open(image_path).convert('RGB')
        original_mask = np.array(Image.open(mask_path).convert('L'))

        # 预测
        _, predicted_mask = predict_image(trained_model, image_path, image_transform)

        # 可视化
        visualize_prediction(
            original_image,
            original_mask,
            predicted_mask,
            ATR_CLASSES,
            f'atr_prediction_{i + 1}.png'
        )

    print("所有任务完成!")


if __name__ == "__main__":
    main()
