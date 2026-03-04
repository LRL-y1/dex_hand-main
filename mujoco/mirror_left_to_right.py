import trimesh
import os
import sys

def mirror_stl(input_path, output_path, mirror_axis="x"):
    """
    镜像 STL 文件
    :param input_path: 左手 STL 文件路径
    :param output_path: 生成的右手 STL 文件路径
    :param mirror_axis: 镜像轴（x/y/z，默认x轴）
    """
    try:
        # 加载左手 STL 网格
        mesh = trimesh.load(input_path)
        print(f"✅ 成功加载：{os.path.basename(input_path)}")
        
        # 定义镜像缩放因子（x轴镜像）
        scale = [-1, 1, 1]  # x轴取反，y/z不变（左右手镜像核心）
        mesh.apply_scale(scale)
        
        # 导出右手 STL 文件（保留原格式）
        mesh.export(output_path)
        print(f"✅ 成功生成：{os.path.basename(output_path)}")
        return True
    
    except Exception as e:
        print(f"❌ 处理失败 {os.path.basename(input_path)}：{str(e)}")
        return False

def batch_mirror(mesh_dir):
    """
    批量处理（遍历所有子文件夹，兼容多种命名规则）
    :param mesh_dir: meshes 文件夹路径
    """
    # 检查文件夹是否存在
    if not os.path.exists(mesh_dir):
        print(f"❌ 错误：文件夹不存在 → {mesh_dir}")
        return
    
    # 定义左手文件的匹配关键词（适配你的小写 l_ 开头）
    left_keywords = ["l_", "left_", "Left_"]
    processed_count = 0
    
    print(f"📂 开始扫描文件夹：{mesh_dir}")
    # 遍历所有文件（包括子文件夹）
    for root, dirs, files in os.walk(mesh_dir):
        for fname in files:
            # 只处理 STL 文件（忽略大小写）
            if not fname.lower().endswith(".stl"):
                continue
            
            # 打印所有扫描到的 STL 文件（方便排查）
            print(f"🔍 扫描到 STL 文件：{fname}")
            
            # 匹配左手文件
            is_left_file = False
            new_fname = fname
            for keyword in left_keywords:
                if fname.startswith(keyword):
                    is_left_file = True
                    # 替换为右手关键词
                    if keyword == "l_":
                        new_fname = fname.replace(keyword, "r_", 1)
                    elif keyword == "left_":
                        new_fname = fname.replace(keyword, "right_", 1)
                    elif keyword == "Left_":
                        new_fname = fname.replace(keyword, "Right_", 1)
                    break
            
            # 如果是左手文件，执行镜像
            if is_left_file:
                input_path = os.path.join(root, fname)
                output_path = os.path.join(root, new_fname)
                
                # 跳过已存在的文件
                if os.path.exists(output_path):
                    print(f"⏭️ 已存在，跳过：{new_fname}")
                    continue
                
                # 执行镜像
                if mirror_stl(input_path, output_path):
                    processed_count += 1
            else:
                print(f"🚫 非左手文件，跳过：{fname}")
    
    print(f"\n📊 批量处理完成！共生成 {processed_count} 个右手文件")

if __name__ == "__main__":
    # ========== 务必确认这个路径和你的实际路径一致 ==========
    MESH_DIRECTORY = r"D:\Dexterous-Hand-Model\TactiSim-main\mujoco\mujoco_model\meshes"
    
    # 执行批量镜像
    print("=====================================")
    print("开始批量镜像左手 STL → 右手 STL...")
    print("=====================================")
    batch_mirror(MESH_DIRECTORY)
    print("=====================================")