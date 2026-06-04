import pandas as pd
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

# 1. Lấy tên 10 cột hành vi A1 đến A10
# Tùy theo dataset của bạn, tên cột có thể là 'A1', 'A2_Score', v.v.
# Đoạn code này tự động lọc các cột chứa chữ 'A' và nằm ở 10 vị trí đầu
a_cols = [col for col in df.columns if col.startswith('A') and col != 'Age_Mons'][:10]

# 2. CHUẨN BỊ DỮ LIỆU
# Tính tỷ lệ % mắc từng khiếm khuyết cho CẢ 2 NHÓM (Yes và No)
# Chuyển vị bảng (.T) để 10 câu hỏi nằm ở trục tung (y), Yes/No nằm ở trục hoành (x)
heatmap_data = df.groupby('Class')[a_cols].mean().T * 100

# Sắp xếp lại để cột 'No' đứng trước, 'Yes' đứng sau
if 'No' in heatmap_data.columns and 'Yes' in heatmap_data.columns:
    heatmap_data = heatmap_data[['No', 'Yes']]

# Trích xuất riêng dữ liệu của nhóm Nguy cơ (Yes) để vẽ Radar
risk_percentages = heatmap_data['Yes']

# ==========================================
# KHỞI TẠO KHUNG HÌNH (1 HÀNG, 2 CỘT)
# ==========================================
fig = plt.figure(figsize=(16, 7))

# --- BIỂU ĐỒ 1: RADAR CHART (Bên Trái) ---
# polar=True là bắt buộc để vẽ mạng nhện
ax1 = fig.add_subplot(121, polar=True)

categories = risk_percentages.index.tolist()
N = len(categories)

# Tính toán các góc tọa độ
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1] # Nối điểm cuối với điểm đầu để khép kín vòng

values = risk_percentages.tolist()
values += values[:1]

ax1.plot(angles, values, color='#e74c3c', linewidth=2.5, linestyle='solid')
ax1.fill(angles, values, color='#e74c3c', alpha=0.3)

plt.xticks(angles[:-1], categories, size=11, fontweight='bold')
ax1.set_rlabel_position(0)
plt.yticks([20, 40, 60, 80, 100], ["20%", "40%", "60%", "80%", "100%"], color="grey", size=10)
plt.ylim(0, 100)
ax1.set_title("Dấu vân tay hành vi\nnhóm Trẻ có Nguy cơ (Class = Yes)",
              size=14, fontweight='bold', pad=20)

# --- BIỂU ĐỒ 2: HEATMAP (Bên Phải) ---
ax2 = fig.add_subplot(122)

# annot=True để hiện số %, fmt=".1f" để lấy 1 chữ số thập phân
sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap="Reds",
            linewidths=1, ax=ax2, cbar_kws={'label': 'Tỷ lệ mắc phải (%)'},
            annot_kws={'fontsize': 11, 'fontweight': 'bold'})

ax2.set_title("Đối chiếu Tỷ lệ mắc khiếm khuyết\ngiữa nhóm An toàn và Nguy cơ",
              size=14, fontweight='bold', pad=20)
ax2.set_ylabel("Các dấu hiệu Q-Chat-10", fontsize=12)
ax2.set_xlabel("Cảnh báo Nguy cơ (Class)", fontsize=12)

# Hiển thị
plt.tight_layout(pad=3.0)
plt.show()

# 3. TÌM TỰ ĐỘNG TOP 3 ĐỂ ĐƯA LÊN SLIDE
print("=== TOP 3 KHIẾM KHUYẾT ĐỂ ĐƯA VÀO BÁO CÁO ===")
print(risk_percentages.sort_values(ascending=False).head(3))