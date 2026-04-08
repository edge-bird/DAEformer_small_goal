import numpy as np
from PIL import Image
import os

def npz_to_png(npz_path, output_dir="npz_images"):
    """
    将 NPZ 文件中的数组转换为 PNG 图片
    :param npz_path: .npz 文件路径
    :param output_dir: 输出图片的文件夹
    """
    # 创建输出文件夹
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 加载 NPZ 文件
    with np.load(npz_path, allow_pickle=True) as data:
        # 遍历 NPZ 里的所有数组
        for array_name, array_data in data.items():
            print(f"正在处理：{array_name}，数组形状：{array_data.shape}")
            
            # 处理数据：归一化到 0-255
            arr = array_data.astype(np.float32)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
            arr = arr.astype(np.uint8)
            
            # 保存为 PNG
            save_path = os.path.join(output_dir, f"{array_name}.png")
            
            # 支持 2D(灰度) / 3D(RGB) 数组
            if len(arr.shape) == 2:
                img = Image.fromarray(arr, mode='L')  # 灰度图
            elif len(arr.shape) == 3 and arr.shape[-1] in [1, 3, 4]:
                img = Image.fromarray(arr)            # RGB/RGBA图
            else:
                print(f"跳过 {array_name}：不支持的形状 {arr.shape}")
                continue
            
            img.save(save_path)
            print(f"✅ 已保存：{save_path}\n")

# ====================== 使用方法 ======================
if __name__ == "__main__":
    # 把这里改成你的 NPZ 文件路径
    INPUT_NPZ = "split_resultw.npz"
    # 输出文件夹
    OUTPUT_FOLDER = "output_png"
    
    npz_to_png(INPUT_NPZ, OUTPUT_FOLDER)