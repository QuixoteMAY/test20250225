import os
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from scipy.spatial.distance import cosine
from tqdm import tqdm
import csv

# 1. 加载预训练模型（使用ResNet18提取内容特征）
model = models.resnet18(pretrained=True)
model = torch.nn.Sequential(*list(model.children())[:-1])
model.eval()

# 2. 图像预处理方法
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# 3. 提取单张图片的特征向量
def extract_feature(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        img = transform(img).unsqueeze(0)
        with torch.no_grad():
            feature = model(img).squeeze().numpy()
        return feature
    except Exception as e:
        print(f"读取图片失败：{image_path}，错误信息：{e}")
        return None

# 4. 扫描文件夹，提取所有图片特征
def get_folder_features(folder_path):
    features = {}
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        ext = os.path.splitext(filename)[1].lower()
        if os.path.isfile(file_path) and ext in valid_extensions:
            feature = extract_feature(file_path)
            if feature is not None:
                features[filename] = feature
    return features

# 5. 比较两个文件夹，输出相似图片并记录
def compare_folders(folder1, folder2, threshold=0.2, output_file='similar_images.csv'):
    features1 = get_folder_features(folder1)
    features2 = get_folder_features(folder2)

    if not features1:
        print(f"文件夹1 ({folder1}) 中没有有效图片！")
        return
    if not features2:
        print(f"文件夹2 ({folder2}) 中没有有效图片！")
        return

    print(f"开始比对：文件夹1有{len(features1)}张图片，文件夹2有{len(features2)}张图片")

    similar_pairs = []

    # 用两层循环 + 进度条
    for name1, feat1 in tqdm(features1.items(), desc="比对中"):
        for name2, feat2 in features2.items():
            similarity = 1 - cosine(feat1, feat2)
            if similarity > (1 - threshold):
                similar_pairs.append((name1, name2, similarity))

    # 输出比对结果
    if similar_pairs:
        print(f"\n找到{len(similar_pairs)}组相似图片，保存到 {output_file}")

        # 保存到csv文件，指定utf-8-sig编码，避免中文乱码
        with open(output_file, mode='w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            # 表头写得更清楚
            writer.writerow(["文件夹1中的图片名", "文件夹2中的图片名", "两者相似度（越接近1越相似）"])
            for name1, name2, sim in similar_pairs:
                writer.writerow([name1, name2, f"{sim:.4f}"])  # 相似度保留4位小数
    else:
        print("\n没有找到相似图片！")

# 6. 设置文件夹路径（换成你自己的）
folder_path1 = r'C:/Users/Admin/Desktop/1'
folder_path2 = r'C:/Users/Admin/Desktop/2'

# 7. 开始执行比对
compare_folders(folder_path1, folder_path2)


#更新了一次这个文件