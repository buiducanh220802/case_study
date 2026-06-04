import pandas as pd
from sqlalchemy import column
from ydata_profiling import ProfileReport
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD DỮ LIỆU
df = pd.read_csv("Toddler Autism dataset July 2018.csv")
# profile = ProfileReport(data, title="July 2018")
# profile.to_file("July 2018.html")
# print(data.describe())


# 2. XÓA RÒ RỈ DỮ LIỆU (Data Leakage)
# Xóa cột tổng điểm vì nó sinh ra trực tiếp biến Class
df = df.drop(columns=['Qchat-10-Score'])
df = df.drop(columns=['Case_No'])

# Đổi tên cột cho dễ thao tác (bỏ khoảng trắng ở cuối)
df.rename(columns={'Class/ASD Traits ': 'Class'}, inplace=True)

# Thiết lập style
plt.style.use('seaborn-v0_8-whitegrid')

# Đảm bảo cột Class_Num đã tồn tại (1: Yes, 0: No)
if 'Class_Num' not in df.columns:
    df['Class_Num'] = df['Class'].apply(lambda x: 1 if x == 'Yes' else 0)


# 1. TẠO HÀM TỔNG QUÁT CHẠY PERMUTATION TEST
def run_permutation_test(data, group_col, val_high, val_low, iterations=5000):
    """
    Hàm thực hiện A/B Testing (Permutation) bằng cách xáo trộn nhãn.
    - val_high: giá trị nhóm có nguy cơ cao (vd: 'm', 'yes')
    - val_low: giá trị nhóm có nguy cơ thấp (vd: 'f', 'no')
    """
    # Tính độ chênh lệch thực tế (Observed Difference)
    rate_high = data[data[group_col] == val_high]['Class_Num'].mean()
    rate_low = data[data[group_col] == val_low]['Class_Num'].mean()
    obs_diff = rate_high - rate_low

    # Chạy mô phỏng
    labels = data['Class_Num'].values
    simulated_diffs = []

    # Lấy index của từng nhóm để tính toán nhanh hơn trong vòng lặp
    mask_high = (data[group_col] == val_high).values
    mask_low = (data[group_col] == val_low).values

    for _ in range(iterations):
        shuffled = np.random.permutation(labels)
        sim_rate_high = shuffled[mask_high].mean()
        sim_rate_low = shuffled[mask_low].mean()
        simulated_diffs.append(sim_rate_high - sim_rate_low)

    simulated_diffs = np.array(simulated_diffs)

    # Tính p-value (Tỷ lệ các lần mô phỏng có chênh lệch lớn hơn hoặc bằng thực tế)
    p_value = np.count_nonzero(simulated_diffs >= obs_diff) / iterations

    return obs_diff, p_value, simulated_diffs


# 2. THỰC THI CHO 3 BIẾN SỐ
variables_to_test = [
    ('Sex', 'm', 'f', 'Giới tính (Nam - Nữ)'),
    ('Jaundice', 'yes', 'no', 'Vàng da (Có - Không)'),
    ('Family_mem_with_ASD', 'yes', 'no', 'Di truyền (Có - Không)')
]

results = []
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Chạy vòng lặp qua 3 biến và vẽ biểu đồ ngay lập tức
for i, (col, v_high, v_low, title) in enumerate(variables_to_test):
    obs_diff, p_val, sim_diffs = run_permutation_test(df, col, v_high, v_low)

    # Lưu kết quả
    results.append({'Yếu tố': title, 'Chênh lệch thực tế': f"{obs_diff * 100:.2f}%", 'p-value': p_val})

    # Vẽ biểu đồ phân phối
    sns.histplot(sim_diffs, bins=30, ax=axes[i], color='lightgray', edgecolor='black', stat='density')
    axes[i].axvline(obs_diff, color='red', linestyle='dashed', linewidth=2.5,
                    label=f'Thực tế: {obs_diff * 100:.2f}%\np-value: {p_val:.4f}')
    axes[i].set_title(f'Phân phối $H_0$: {title}', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Chênh lệch tỷ lệ mô phỏng')
    axes[i].set_ylabel('Mật độ' if i == 0 else '')
    axes[i].legend(loc='upper right')

plt.tight_layout()
plt.show()

# 3. IN BẢNG TỔNG KẾT
print("===== KẾT QUẢ KIỂM ĐỊNH A/B (5000 LẦN MÔ PHỎNG) =====")
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))