# 左手基本实现要求，但没抓到物体
import time               
import mujoco             
from mujoco import viewer 
import numpy as np        
import os                 
import matplotlib.pyplot as plt 
from mjcb_sensor.win import TSensor 

# 注册触觉传感器回调函数
TSensor.register_sensor_callback()

# ===================== 核心适配：匹配你的XML左手执行器命名 =====================
# 1. 左臂关节执行器前缀（对应XML：left_mot_joint1~6）
LEFT_ARM_ACTUATOR_PREFIX = "left_mot_"
# 2. 左手手指执行器前缀（对应XML：act_left_joint1_1~5_4）
LEFT_HAND_ACTUATOR_PREFIX = "act_left_"

# 原有抓握角度（保留原数值，无需修改）
grasp_qpos = np.array([
    0.514,0.686,0.539,    # 拇指3个关节（对应act_left_joint1_1/2/3）
    0.664,0.948,0.795,    # 食指3个关节（对应act_left_joint2_1/2/3）
    0.748,0.997,0.847,    # 中指3个关节（对应act_left_joint3_1/2/3）
    0.687,0.916,0.762,    # 无名指3个关节（对应act_left_joint4_1/2/3）
    0.416,0.924,0.77      # 小指3个关节（对应act_left_joint5_1/2/3）
])

# 第二步：左手腕锁定 + 左臂垂直举升（匹配XML命名）
vertical_lift_base_ctrl = {
    LEFT_ARM_ACTUATOR_PREFIX + "joint1": 0.5,    # left_mot_joint1
    LEFT_ARM_ACTUATOR_PREFIX + "joint2": -1.57,  # left_mot_joint2
    LEFT_ARM_ACTUATOR_PREFIX + "joint5": 0.28,   # left_mot_joint5
    LEFT_ARM_ACTUATOR_PREFIX + "joint6": 1.57    # left_mot_joint6
}

# 第三步：左臂根部反向45°（下放，匹配XML命名）
arm_root_vertical_45_ctrl = {
    LEFT_ARM_ACTUATOR_PREFIX + "joint1": -0.285, # left_mot_joint1
    LEFT_ARM_ACTUATOR_PREFIX + "joint2": -1.57,
    LEFT_ARM_ACTUATOR_PREFIX + "joint5": 0.28,
    LEFT_ARM_ACTUATOR_PREFIX + "joint6": 1.57
}

# 第四步：左手腕倾斜90°（匹配XML命名）
wrist_ground_tilt_90_ctrl = {
    LEFT_ARM_ACTUATOR_PREFIX + "joint1": -0.285,
    LEFT_ARM_ACTUATOR_PREFIX + "joint2": -1.57,
    LEFT_ARM_ACTUATOR_PREFIX + "joint5": 0.28,
    LEFT_ARM_ACTUATOR_PREFIX + "joint6": 2.57     # left_mot_joint6
}

# ===================== 全局参数（保留原有） =====================
current_qpos = np.zeros((15,))  # 左手15个手指关节当前角度
step_ratio = 0.03               # 手指抓握平滑步长
vertical_step = 0.08            # 手臂/手腕运动步长
tolerance = 0.002               # 角度误差容忍值
Fc_data = []                    # 左手触觉传感器数据缓存

# 动作阶段完成标记
grasp_done = False              
lift_base_done = False          
arm_vertical_45_done = False    
wrist_tilt_90_done = False      

# ===================== 核心工具函数（精准匹配XML命名） =====================
def set_actuator_ctrl(actuator_name, value):
    """
    通用执行器控制函数：精准匹配XML中的执行器名称
    """
    # 获取执行器ID（确保只控制左手执行器）
    act_id = mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
    if act_id == -1:
        raise ValueError(f"执行器 {actuator_name} 在XML中未找到！请检查名称")
    Data.ctrl[act_id] = value

def hold_left_finger_tight():
    """ 仅控制左手手指：全程保持抓紧（匹配XML的act_left_joint1_1~5_3） """
    # 强制赋值为目标抓握角度
    for i in range(15):
        current_qpos[i] = grasp_qpos[i]
    
    # 左手手指执行器列表（严格匹配XML命名：act_left_joint1_1~5_3）
    left_finger_actuators = [
        # 拇指（3个关节）
        LEFT_HAND_ACTUATOR_PREFIX + "joint1_1",
        LEFT_HAND_ACTUATOR_PREFIX + "joint1_2",
        LEFT_HAND_ACTUATOR_PREFIX + "joint1_3",
        # 食指（3个关节）
        LEFT_HAND_ACTUATOR_PREFIX + "joint2_1",
        LEFT_HAND_ACTUATOR_PREFIX + "joint2_2",
        LEFT_HAND_ACTUATOR_PREFIX + "joint2_3",
        # 中指（3个关节）
        LEFT_HAND_ACTUATOR_PREFIX + "joint3_1",
        LEFT_HAND_ACTUATOR_PREFIX + "joint3_2",
        LEFT_HAND_ACTUATOR_PREFIX + "joint3_3",
        # 无名指（3个关节）
        LEFT_HAND_ACTUATOR_PREFIX + "joint4_1",
        LEFT_HAND_ACTUATOR_PREFIX + "joint4_2",
        LEFT_HAND_ACTUATOR_PREFIX + "joint4_3",
        # 小指（3个关节）
        LEFT_HAND_ACTUATOR_PREFIX + "joint5_1",
        LEFT_HAND_ACTUATOR_PREFIX + "joint5_2",
        LEFT_HAND_ACTUATOR_PREFIX + "joint5_3"
    ]
    
    # 逐个设置左手手指执行器值
    for idx, act_name in enumerate(left_finger_actuators):
        set_actuator_ctrl(act_name, current_qpos[idx])

def move_left_arm_vertical(joint_suffix, target_val):
    """ 仅控制左手臂做纯垂直运动（匹配XML的left_mot_joint1） """
    # 锁定左手腕关节（left_mot_joint2/5/6）
    set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint2", -1.57)
    set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint5", 0.28)
    set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint6", 1.57)
    
    # 左手臂目标关节完整名称（如left_mot_joint1）
    full_arm_act_name = LEFT_ARM_ACTUATOR_PREFIX + joint_suffix
    # 获取当前控制值
    curr_val = Data.ctrl[mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_ACTUATOR, full_arm_act_name)]
    diff = target_val - curr_val
    
    # 平滑逼近目标值
    if abs(diff) > 0.003:
        set_actuator_ctrl(full_arm_act_name, curr_val + diff * vertical_step)
        return False
    else:
        set_actuator_ctrl(full_arm_act_name, target_val)
        return True

def move_left_wrist_tilt(target_val):
    """ 仅控制左手腕倾斜（匹配XML的left_mot_joint6） """
    # 锁定左手臂根部（left_mot_joint1）和手腕其他关节
    set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint1", -0.285)
    set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint2", -1.57)
    set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint5", 0.28)
    
    # 左手腕倾斜执行器名称（left_mot_joint6）
    wrist_act_name = LEFT_ARM_ACTUATOR_PREFIX + "joint6"
    curr_val = Data.ctrl[mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_ACTUATOR, wrist_act_name)]
    diff = target_val - curr_val
    
    # 平滑逼近目标值
    if abs(diff) > 0.003:
        set_actuator_ctrl(wrist_act_name, curr_val + diff * vertical_step)
        return False
    else:
        set_actuator_ctrl(wrist_act_name, target_val)
        return True

# ===================== 核心流程函数（仅控制左手） =====================
def process(frame):
    global grasp_done, lift_base_done, arm_vertical_45_done, wrist_tilt_90_done

    # 阶段0：初始化（仅初始化左手）
    if frame == 10:
        # 左手臂初始位置（匹配XML的left_mot_joint1~6）
        set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint1", 0.05)
        set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint2", -1.5708-0.28)
        set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint5", 0.28)
        set_actuator_ctrl(LEFT_ARM_ACTUATOR_PREFIX + "joint6", 1.5708)
        # 左手拇指初始位置（匹配XML的act_left_joint1_1）
        set_actuator_ctrl(LEFT_HAND_ACTUATOR_PREFIX + "joint1_1", 1.5708)
        print("🔄 左手初始化完成")

    # 阶段1：左手抓握物体（100~1600帧）
    elif 100 <= frame < 1600 and not grasp_done:
        all_ok = True
        # 左手手指执行器列表（匹配XML）
        left_finger_actuators = [
            LEFT_HAND_ACTUATOR_PREFIX + "joint1_1", LEFT_HAND_ACTUATOR_PREFIX + "joint1_2", LEFT_HAND_ACTUATOR_PREFIX + "joint1_3",
            LEFT_HAND_ACTUATOR_PREFIX + "joint2_1", LEFT_HAND_ACTUATOR_PREFIX + "joint2_2", LEFT_HAND_ACTUATOR_PREFIX + "joint2_3",
            LEFT_HAND_ACTUATOR_PREFIX + "joint3_1", LEFT_HAND_ACTUATOR_PREFIX + "joint3_2", LEFT_HAND_ACTUATOR_PREFIX + "joint3_3",
            LEFT_HAND_ACTUATOR_PREFIX + "joint4_1", LEFT_HAND_ACTUATOR_PREFIX + "joint4_2", LEFT_HAND_ACTUATOR_PREFIX + "joint4_3",
            LEFT_HAND_ACTUATOR_PREFIX + "joint5_1", LEFT_HAND_ACTUATOR_PREFIX + "joint5_2", LEFT_HAND_ACTUATOR_PREFIX + "joint5_3"
        ]
        
        # 逐手指关节逼近目标抓握角度
        for i in range(15):
            remain = grasp_qpos[i] - current_qpos[i]
            if abs(remain) > tolerance:
                current_qpos[i] += remain * step_ratio
                all_ok = False
        
        # 应用到左手手指执行器
        for idx, act_name in enumerate(left_finger_actuators):
            set_actuator_ctrl(act_name, current_qpos[idx])
        
        if all_ok:
            grasp_done = True
            print("✅ 左手已稳稳抓住物体")

    # 抓握完成后，全程保持左手抓紧
    if grasp_done:
        hold_left_finger_tight()

    # 阶段2：左手臂垂直举升（1600~2800帧）
    if grasp_done and 1600 <= frame < 2800 and not lift_base_done:
        lift_base_done = move_left_arm_vertical("joint1", 0.5)
        if lift_base_done:
            print("✅ 左手第二步完成：垂直举升")

    # 阶段3：左手臂根部反向45°（下放，2800~4000帧）
    if lift_base_done and 2800 <= frame < 4000 and not arm_vertical_45_done:
        arm_vertical_45_done = move_left_arm_vertical("joint1", -0.285)
        if arm_vertical_45_done:
            print("✅ 左手第三步完成：手臂根部反向45°（下放）")

    # 阶段4：左手腕倾斜90°（4000~5200帧）
    if arm_vertical_45_done and 4000 <= frame < 5200 and not wrist_tilt_90_done:
        wrist_tilt_90_done = move_left_wrist_tilt(2.57)
        if wrist_tilt_90_done:
            print("✅ 左手第四步完成：手腕水平倾斜90°，全程抓紧")

    # 触觉传感器数据采集（仅采集左手传感器）
    # 请根据XML中左手触觉传感器名称调整（示例：left_TS-F-A-1）
    left_sensor_name = "left_TS-F-A-1"  
    user1_id = mujoco.mj_name2id(Model, mujoco.mjtObj.mjOBJ_SENSOR, left_sensor_name)
    if user1_id != -1:
        adr = Model.sensor_adr[user1_id]
        sdata = Data.sensordata[[1,2,12,13,23,24,34,35,45,46] + adr]
        Fc_data.append(sdata.copy())

# ===================== 数据可视化（保留原有） =====================
def plt_fc():
    os.makedirs("./sensor_data", exist_ok=True)
    plt.figure(figsize=(12,8))
    data = np.array(Fc_data)
    x = np.arange(len(data))
    fingers = ["th","ff","mf","rf","lf"]  # 拇指/食指/中指/无名指/小指
    for i in range(5):
        plt.plot(x, data[:,i*2], label=f"{fingers[i]} normal")
        plt.plot(x, data[:,i*2+1], label=f"{fingers[i]} tan", linestyle="--")
    plt.title("Left Hand: Grasp → Lift → ArmDown45° → WristTilt90 (Hold Tight)")
    plt.xlabel("Frame")
    plt.ylabel("Force N")
    plt.legend()
    plt.savefig("./sensor_data/left_hand_action_final_hold.png")
    plt.close()

# ===================== 仿真启动（保留原有） =====================
def mujoco_viewer():
    frame = 0
    with viewer.launch_passive(Model, Data) as V:
        while V.is_running():
            t0 = time.time()
            process(frame)
            mujoco.mj_step(Model, Data)
            with V.lock():
                V.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
                V.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = 1
            V.sync()
            dt = Model.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)
            frame +=1
            if frame >= 5500:
                print("🎉 左手全部动作完成，全程抓紧！")
                break

# ===================== 主函数（适配你的模型路径） =====================
if __name__ == "__main__":
    # 修改为你的双手臂模型实际路径
    xml_path = "./mujoco_model/DualArm_Pour_Fixed_v2_1.xml"
    # 加载模型和数据
    Model = mujoco.MjModel.from_xml_path(xml_path)
    Data = mujoco.MjData(Model)
    # 启动仿真+绘图
    mujoco_viewer()
    plt_fc()