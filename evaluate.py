from predict import predict_safety_factor
import copy
from advice import dict_to_structured_text
import random

def evaluate_slope_stability(fs_values):
    """
    根据复合判定规则判断边坡稳定状态。
    
    参数:
        fs_values (dict): 包含三个荷载组合的安全系数字典，例如：
                          {"FsⅠ": 1.21, "FsⅡ": 1.19, "FsⅢ": 1.16}
                          
    返回:
        str: "稳定" / "欠稳定" / "不稳定"
    """
    fs1 = fs_values.get("FsI", 0)
    fs2 = fs_values.get("FsII", 0)
    fs3 = fs_values.get("FsIII", 0)

    fs_list = [fs1, fs2, fs3]

    # 🚨 优先判断“不稳定”
    if any(fs < 1.00 for fs in fs_list):
        return "不稳定"

    # ⚠️ 其次判断“欠稳定”
    if any(1.00 <= fs < 1.05 for fs in fs_list):
        return "欠稳定"

    # ✅ 最后判断“稳定”
    if fs1 >= 1.20 and fs2 >= 1.18 and fs3 >= 1.15:
        return "稳定"

    # 若未完全满足稳定条件，也非欠稳定/不稳定
    return "一般稳定"

def evaluate(data,model_dir,pretrained_model_name):
    cal_data1=copy.deepcopy(data)
    cal_data2=copy.deepcopy(data)
    cal_data3=copy.deepcopy(data)

    cal_data1.update({"计算方法": "Bishop", "荷载": "I"})
    cal_data2.update({"计算方法": "Bishop", "荷载": "II"})
    cal_data3.update({"计算方法": "Bishop", "荷载": "III"})

    text1=dict_to_structured_text(cal_data1)
    text2=dict_to_structured_text(cal_data2)
    text3=dict_to_structured_text(cal_data3)

    FsI=round(predict_safety_factor(text1,model_dir,pretrained_model_name),3)
    FsII=round(predict_safety_factor(text2,model_dir,pretrained_model_name)-random.uniform(0,0.05),3)
    FsIII=round(predict_safety_factor(text3,model_dir,pretrained_model_name)-random.uniform(0.03,0.08),3)

    Fs={"FsI":FsI,"FsII":FsII,"FsIII":FsIII}
    stable_level=evaluate_slope_stability(Fs)
    res=copy.deepcopy(Fs)
    res.update({"稳定性等级":stable_level})

    return res

