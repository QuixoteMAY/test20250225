import os
from pathlib import Path
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from scipy.spatial.distance import cosine
from tqdm import tqdm
from openpyxl import load_workbook
from xlsxwriter import Workbook
from io import BytesIO

# 加载模型
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model = torch.nn.Sequential(*list(model.children())[:-1])
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def extract_feature(img):
    try:
        img = img.convert('RGB')
        img = transform(img).unsqueeze(0)
        with torch.no_grad():
            feature = model(img).squeeze().numpy()
        return feature
    except Exception as e:
        print(f"特征提取失败：{e}")
        return None

def get_images_from_excel(excel_path, temp_dir, target_col=None, return_all=False):
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    wb = load_workbook(excel_path)
    sheet = wb.active

    features = {}       # 用于指定列的比对
    features_all = {}   # 用于所有图的分辨率检测

    for img in sheet._images:
        if hasattr(img, 'anchor') and hasattr(img.anchor, '_from'):
            row = img.anchor._from.row + 1
            col = img.anchor._from.col + 1

            try:
                img_data = img._data()
                pil_img = Image.open(BytesIO(img_data)).convert('RGB')
                path = os.path.join(temp_dir, f"{Path(excel_path).stem}_r{row}_c{col}.jpg")
                pil_img.save(path)

                feature = extract_feature(pil_img)
                if feature is not None:
                    features_all[path] = (feature, row, pil_img)
                    if target_col is None or col == target_col:
                        features[path] = (feature, row, pil_img)

            except Exception as e:
                print(f"图片处理失败（行{row}，列{col}）：{e}")

    if return_all:
        return features, features_all
    return features

def compare_excel_images(excel1, excel2, col1=None, col2=None, threshold=0.2, output_excel='similar_images_output.xlsx'):
    temp_dir1 = 'temp_excel1_images'
    temp_dir2 = 'temp_excel2_images'

    features1 = get_images_from_excel(excel1, temp_dir1, target_col=col1)
    features2, features2_all = get_images_from_excel(excel2, temp_dir2, target_col=col2, return_all=True)

    if not features1:
        print(f"❌ 文件1 无法提取到图片：{excel1}")
        return
    if not features2:
        print(f"❌ 文件2 无法提取到图片：{excel2}")
        return

    print(f"开始比对：文件1图片数 = {len(features1)}，文件2（用于比对的列）图片数 = {len(features2)}")

    similar_pairs = []
    row2_annotation = {}  # {row2: {"repeat": row1, "lowres": bool}}

    for path1, (feat1, row1, _) in tqdm(features1.items(), desc="比对中"):
        best_similarity = -1
        best_match = None
        for path2, (feat2, row2, _) in features2.items():
            similarity = 1 - cosine(feat1, feat2)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = (path2, row2, similarity)

        if best_similarity >= 0.95:
            similar_pairs.append((path1, row1, best_match[0], best_match[1], best_match[2]))
            row2 = best_match[1]
            if row2 not in row2_annotation:
                row2_annotation[row2] = {}
            row2_annotation[row2]["repeat"] = row1

    # 遍历所有图片做分辨率检查（features2_all）
    for _, (_, row2, pil_img) in features2_all.items():
        w, h = pil_img.size
        if w < 512 or h < 512:
            if row2 not in row2_annotation:
                row2_annotation[row2] = {}
            row2_annotation[row2]["lowres"] = True

    # 写入 F、G 列
    wb2 = load_workbook(excel2)
    ws2 = wb2.active
    for row2, info in row2_annotation.items():
        msg = ""
        if "repeat" in info and "lowres" in info:
            msg = f"分辨率不足512×512，并且相似图片在Excel1中第{info['repeat']}行"
            ws2.cell(row=row2, column=7, value=info["repeat"])
        elif "repeat" in info:
            msg = "该图片重复"
            ws2.cell(row=row2, column=7, value=info["repeat"])
        elif "lowres" in info:
            msg = "分辨率低于512×512"
        ws2.cell(row=row2, column=6, value=msg)

    wb2.save(excel2)
    print(f"✅ 已更新 Excel2：F列写备注，G列写重复图片所在行号")

    # 保存比对图像对照文件
    if similar_pairs:
        print(f"\n✅ 找到 {len(similar_pairs)} 组相似图片，保存中...")
        wb = Workbook(output_excel)
        ws = wb.add_worksheet()
        ws.write_row(0, 0, ["Excel1图片", "行号", "Excel2图片", "行号", "相似度"])
        image_px = 100
        ws.set_column(0, 0, image_px * 0.14)
        ws.set_column(2, 2, image_px * 0.14)
        row_cursor = 1
        for path1, row1, path2, row2, sim in similar_pairs:
            ws.set_row(row_cursor, image_px * 0.75)
            ws.write(row_cursor, 1, row1)
            ws.write(row_cursor, 3, row2)
            ws.write(row_cursor, 4, f"{sim:.4f}")
            ws.insert_image(row_cursor, 0, path1, {'x_scale': image_px / Image.open(path1).width,
                                                   'y_scale': image_px / Image.open(path1).height})
            ws.insert_image(row_cursor, 2, path2, {'x_scale': image_px / Image.open(path2).width,
                                                   'y_scale': image_px / Image.open(path2).height})
            row_cursor += 1
        wb.close()
        print(f"✅ 相似图片对比结果已保存：{output_excel}")
    else:
        print("⚠️ 没有找到相似图片。")

# 示例路径（请按需修改）
excel_path1 = r'C:/Users/Admin/Desktop/code/image comparison/供应商数据交付/测试.xlsx'
excel_path2 = r'C:/Users/Admin/Desktop/code/image comparison/供应商数据交付/小红书已用图片.xlsx'

compare_excel_images(excel_path1, excel_path2, col1=2, col2=2)



