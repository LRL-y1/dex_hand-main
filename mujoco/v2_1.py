#注释版
import time               # 1. 时间控制：用于仿真步长的延时校准
import mujoco             # 2. MuJoCo核心库：加载模型、执行仿真、控制关节
from mujoco import viewer # 3. MuJoCo可视化模块：启动仿真可视化窗口
import numpy as np        # 4. 数值计算：处理关节角度数组、传感器数据
import os                 # 5. 文件系统：创建传感器数据保存目录
import matplotlib.pyplot as plt # 6. 绘图库：可视化触觉传感器力数据
from mjcb_sensor.win import TSensor # 7. 触觉传感器模块：注册传感器回调函数
TSensor.register_sensor_callback()  # 8. 注册触觉传感器回调函数：让仿真过程中能实时采集力数据

# ===================== 抓握角度（全程保持抓紧） =====================
grasp_qpos = np.array([
    0.514,0.686,0.539,    # 拇指3个关节的目标抓握角度（弧度）
    0.664,0.948,0.795,    # 食指3个关节的目标抓握角度
    0.748,0.997,0.847,    # 中指3个关节的目标抓握角度
    0.687,0.916,0.762,    # 无名指3个关节的目标抓握角度
    0.416,0.924,0.77      # 小指3个关节的目标抓握角度
])

# 第二步：手腕水平不动 + 基础垂直举升
vertical_lift_base_ctrl = {
    "mot_joint1": 0.5,    # 手臂根部关节目标值（举升）
    "mot_joint2": -1.57,  # 手腕旋转关节锁定值（≈-90°，弧度）
    "mot_joint5": 0.28,   # 手腕俯仰关节锁定值
    "mot_joint6": 1.57    # 手腕倾斜关节锁定值（≈90°）
}

# 第三步：仅 mot_joint1 手臂根部垂直【反向】45°（核心修改：1.285 → -0.285）
arm_root_vertical_45_ctrl = {
    "mot_joint1": -0.285,  # 核心修改：从“上举1.285”改为“下放-0.285”（反向45°）
    "mot_joint2": -1.57,   # 手腕关节保持锁定
    "mot_joint5": 0.28,
    "mot_joint6": 1.57
}

# 第四步：仅手腕水平倾斜90°（方向正确）
wrist_ground_tilt_90_ctrl = {
    "mot_joint1": -0.285,  # 同步第三步的手臂位置，保持不动
    "mot_joint2": -1.57,   # 手腕旋转关节锁定
    "mot_joint5": 0.28,    # 手腕俯仰关节锁定
    "mot_joint6": 2.57     # 手腕倾斜关节目标值（1.57+1.0≈90°倾斜）
}

# ===================== 全局参数 =====================
current_qpos = np.zeros((15,))  # 9. 手指当前关节角度：初始化为0，逐帧逼近grasp_qpos
step_ratio = 0.03               # 10. 手指抓握步长：每次更新3%的差值，保证抓握平滑
vertical_step = 0.08            # 11. 手臂/手腕运动步长：垂直运动的步长（比抓握大，运动更快）
tolerance = 0.002               # 12. 角度误差容忍值：≤0.002弧度时判定为到达目标角度
Fc_data = []                    # 13. 触觉传感器数据缓存：存储每帧的力数据

grasp_done = False              # 14. 抓握完成标记：False=未完成，True=已完成
lift_base_done = False          # 15. 垂直举升完成标记
arm_vertical_45_done = False    # 16. 手臂反向45°完成标记
wrist_tilt_90_done = False      # 17. 手腕倾斜90°完成标记

def set_ctrl(name, value):
    # 18. 根据执行器名称获取内部ID：mjtObj.mjOBJ_ACTUATOR表示“执行器类型”
    id = mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    # 19. 将目标值赋值给MuJoCo的控制数组：直接驱动关节运动
    Data.ctrl[id] = value

def hold_finger_tight():
    """ 关键：全程保持手指抓紧，绝不松开 """
    # 20. 强制将当前手指角度赋值为目标抓握角度
    for i in range(15):
        current_qpos[i] = grasp_qpos[i]
    # 21. 将手指关节控制值写入MuJoCo控制数组：6-21索引对应15个手指关节
    Data.ctrl[6:21] = current_qpos

def move_pure_vertical(joint_name, target_val):
    # 22. 锁定手腕关节：防止垂直运动时手腕晃动
    set_ctrl("mot_joint2", -1.57)
    set_ctrl("mot_joint5", 0.28)
    set_ctrl("mot_joint6", 1.57)
    # 23. 获取当前关节的控制值：读取当前角度
    curr_val = Data.ctrl[mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint_name)]
    # 24. 计算当前值与目标值的差值
    diff = target_val - curr_val
    # 25. 若差值大于阈值（0.003），按步长逼近目标
    if abs(diff) > 0.003:
        set_ctrl(joint_name, curr_val + diff * vertical_step)
        return False  # 26. 返回False：表示未到达目标
    else:
        # 27. 差值达标：直接设置为目标值，避免步长累积误差
        set_ctrl(joint_name, target_val)
        return True   # 28. 返回True：表示到达目标

def move_only_wrist_tilt(target_val):
    # 29. 锁定手臂关节：匹配第三步的手臂位置，防止倾斜时手臂移动
    set_ctrl("mot_joint1", -0.285)  # 核心修改：同步第三步的目标值
    set_ctrl("mot_joint2", -1.57)   # 锁定手腕旋转
    set_ctrl("mot_joint5", 0.28)    # 锁定手腕俯仰
    # 30. 获取手腕倾斜关节（mot_joint6）的当前值
    curr_val = Data.ctrl[mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_ACTUATOR, "mot_joint6")]
    # 31. 计算差值
    diff = target_val - curr_val
    # 32. 步长逼近逻辑（同垂直运动）
    if abs(diff) > 0.003:
        set_ctrl("mot_joint6", curr_val + diff * vertical_step)
        return False
    else:
        set_ctrl("mot_joint6", target_val)
        return True

def process(frame):
    # 33. 声明使用全局变量：修改外部的完成标记
    global grasp_done, lift_base_done, arm_vertical_45_done, wrist_tilt_90_done

    # 阶段0：初始化（第10帧执行）
    if frame == 10:
        # 34. 设置手臂/手腕初始位置：为抓握做准备
        set_ctrl("mot_joint1", 0.05)          # 手臂根部初始值
        set_ctrl("mot_joint2", -1.5708-0.28)  # 手腕旋转初始值（≈-106°）
        set_ctrl("mot_joint5", 0.28)          # 手腕俯仰初始值
        set_ctrl("mot_joint6", 1.5708)        # 手腕倾斜初始值（≈90°）
        set_ctrl("act_joint1_1", 1.5708)      # 额外执行器初始值（辅助关节）
        print("🔄 初始化完成")  # 35. 打印日志：便于调试

    # 阶段1：抓握物体（100~1600帧，未完成抓握时执行）
    elif 100 <= frame < 1600 and not grasp_done:
        all_ok = True  # 36. 标记是否所有手指关节都到达目标
        # 37. 逐手指关节逼近目标抓握角度
        for i in range(15):
            remain = grasp_qpos[i] - current_qpos[i]  # 38. 计算剩余差值
            if abs(remain) > tolerance:  # 39. 差值超过容忍值
                current_qpos[i] += remain * step_ratio  # 40. 按步长更新
                all_ok = False  # 41. 标记未完成
        # 42. 将更新后的手指角度写入控制数组
        Data.ctrl[6:21] = current_qpos
        # 43. 所有关节达标：标记抓握完成
        if all_ok:
            grasp_done = True
            print("✅ 已稳稳抓住物体")

    # 核心逻辑：抓握完成后，全程保持手指抓紧
    if grasp_done:
        hold_finger_tight()  # 44. 调用保握函数，防止手指松开

    # 阶段2：基础垂直举升（1600~2800帧，抓握完成且未举升时执行）
    if grasp_done and 1600 <= frame < 2800 and not lift_base_done:
        # 45. 调用垂直运动函数，目标：mot_joint1=0.5
        lift_base_done = move_pure_vertical("mot_joint1", 0.5)
        if lift_base_done:
            print("✅ 第二步完成")  # 46. 打印阶段完成日志

    # 阶段3：手臂根部反向45°（2800~4000帧，举升完成且未反向时执行）
    if lift_base_done and 2800 <= frame < 4000 and not arm_vertical_45_done:
        # 47. 调用垂直运动函数，目标：mot_joint1=-0.285（下放/反向）
        arm_vertical_45_done = move_pure_vertical("mot_joint1", -0.285)
        if arm_vertical_45_done:
            print("✅ 第三步完成：手臂根部反向45°（下放）")  # 48. 日志更新

    # 阶段4：手腕倾斜90°（4000~5200帧，反向完成且未倾斜时执行）
    if arm_vertical_45_done and 4000 <= frame < 5200 and not wrist_tilt_90_done:
        # 49. 调用手腕倾斜函数，目标：mot_joint6=2.57
        wrist_tilt_90_done = move_only_wrist_tilt(2.57)
        if wrist_tilt_90_done:
            print("✅ 第四步完成：手腕水平倾斜90°，全程抓紧")  # 50. 日志

    # 触觉传感器数据采集（每帧执行）
    # 51. 获取触觉传感器“TS-F-A-1”的内部ID
    user1_id = mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_SENSOR, "TS-F-A-1")
    if user1_id != -1:  # 52. 传感器存在时执行
        adr = Model.sensor_adr[user1_id]  # 53. 获取传感器数据在sensordata中的起始索引
        # 54. 提取指定索引的力数据：[1,2,...46]是手指法向/切向力索引，adr是额外传感器数据
        sdata = Data.sensordata[[1,2,12,13,23,24,34,35,45,46] + adr]
        Fc_data.append(sdata.copy())  # 55. 缓存数据（copy避免引用覆盖）

def plt_fc():
    # 56. 创建传感器数据目录：exist_ok=True避免目录已存在报错
    os.makedirs("./sensor_data", exist_ok=True)
    # 57. 创建绘图窗口：尺寸12×8英寸
    plt.figure(figsize=(12,8))
    # 58. 将缓存数据转为numpy数组：便于数值计算
    data = np.array(Fc_data)
    # 59. 生成x轴（帧数）：长度=数据帧数
    x = np.arange(len(data))
    # 60. 手指名称缩写：th=拇指，ff=食指，mf=中指，rf=无名指，lf=小指
    fingers = ["th","ff","mf","rf","lf"]
    # 61. 逐手指绘制力曲线
    for i in range(5):
        # 62. 绘制法向力（实线）：i*2是法向力索引
        plt.plot(x, data[:,i*2], label=f"{fingers[i]} normal")
        # 63. 绘制切向力（虚线）：i*2+1是切向力索引
        plt.plot(x, data[:,i*2+1], label=f"{fingers[i]} tan", linestyle="--")
    # 64. 设置图表标题：体现完整动作流程
    plt.title("Final: Grasp → Lift → ArmDown45° → WristTilt90 (Hold Tight)")
    plt.xlabel("Frame")  # 65. x轴标签：帧数
    plt.ylabel("Force N")  # 66. y轴标签：力（牛顿）
    plt.legend()  # 67. 显示图例
    # 68. 保存图片：到sensor_data目录，文件名action_final_hold.png
    plt.savefig("./sensor_data/action_final_hold.png")
    plt.close()  # 69. 关闭绘图窗口：释放内存

def mujoco_viewer():
    frame = 0  # 70. 帧数计数器：初始化为0，每帧+1
    # 71. 启动MuJoCo被动可视化窗口：launch_passive表示“手动控制仿真步长”
    with viewer.launch_passive(Model, Data) as V:
        # 72. 窗口运行时循环
        while V.is_running():
            t0 = time.time()  # 73. 记录当前时间：用于校准仿真步长
            process(frame)    # 74. 执行当前帧的动作逻辑
            mujoco.mj_step(Model, Data)  # 75. 推进仿真：执行一次物理引擎步长
            # 76. 锁定可视化窗口：避免多线程冲突
            with V.lock():
                # 77. 显示接触点：便于观察手指与物体的接触状态
                V.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
                V.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = 1  # 78. 显示关节：便于观察关节运动
            V.sync()  # 79. 同步可视化窗口：更新画面
            # 80. 计算仿真步长差值：保证仿真速率稳定
            dt = Model.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)  # 81. 延时：补足步长差值
            frame +=1  # 82. 帧数+1
            # 83. 帧数达到5500时终止仿真：所有动作完成
            if frame >= 5500:
                print("🎉 全部动作完成，全程抓紧！")
                break

if __name__ == "__main__":
    # 84. 定义仿真模型路径：DexHand.xml是机械手掌的模型文件
    xml_path = "./mujoco_model/DexHand.xml"
    # 85. 加载MuJoCo模型：从XML文件创建MjModel对象（物理模型）
    Model = mujoco.MjModel.from_xml_path(xml_path)
    # 86. 创建仿真数据对象：存储仿真过程中的关节、传感器等数据
    Data = mujoco.MjData(Model)
    mujoco_viewer()  # 87. 启动仿真可视化
    plt_fc()         # 88. 仿真结束后绘制传感器数据图