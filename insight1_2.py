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
if 'Qchat-10-Score' in df.columns:
    df = df.drop(columns=['Qchat-10-Score'])
df = df.drop(columns=['Case_No'])
# Đổi tên cột cho dễ thao tác (bỏ khoảng trắng ở cuối)
df.rename(columns={'Class/ASD Traits ': 'Class'}, inplace=True)

# Xem qua dữ liệu
print("Kích thước dataset:", df.shape)

# Thiết lập style và màu sắc
plt.style.use('seaborn-v0_8-whitegrid')
color_dict = {'No': '#2ecc71', 'Yes': '#e74c3c'} # Xanh cho an toàn, Đỏ cho rủi ro

# Thay vì 1 hàng 3 cột, ta vẽ lưới 2 hàng 2 cột cho 4 biểu đồ
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
plt.subplots_adjust(hspace=0.4, wspace=0.3) # Chỉnh khoảng cách giữa các biểu đồ

# ==========================================
# 1. BIỂU ĐỒ TUỔI (AGE_MONS) - Hàng 0, Cột 0
# ==========================================
sns.histplot(data=df, x='Age_Mons', hue='Class', multiple='stack',
             palette=color_dict, bins=12, ax=axes[0, 0], edgecolor='white')
axes[0, 0].set_title('1. Phân phối Độ tuổi và Nguy cơ', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Độ tuổi (Tháng)')
axes[0, 0].set_ylabel('Số lượng trẻ')

# ==========================================
# 2. BIỂU ĐỒ GIỚI TÍNH (SEX) - Hàng 0, Cột 1
# ==========================================
cross_sex = pd.crosstab(df['Sex'], df['Class'], normalize='index') * 100
cross_sex = cross_sex[['No', 'Yes']]
cross_sex.plot(kind='bar', stacked=True, ax=axes[0, 1], color=['#2ecc71', '#e74c3c'], edgecolor='white')
axes[0, 1].set_title('2. Tỷ lệ Nguy cơ theo Giới tính', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Giới tính (f: Nữ, m: Nam)')
axes[0, 1].set_ylabel('Tỷ lệ phần trăm (%)')
axes[0, 1].tick_params(axis='x', rotation=0)

for c in axes[0, 1].containers:
    labels = [f'{w:.1f}%' if w > 0 else '' for w in c.datavalues]
    axes[0, 1].bar_label(c, labels=labels, label_type='center', color='white', fontweight='bold')

# ==========================================
# 3. BIỂU ĐỒ VÀNG DA (JAUNDICE) - Hàng 1, Cột 0
# ==========================================
cross_jaun = pd.crosstab(df['Jaundice'], df['Class'], normalize='index') * 100
cross_jaun = cross_jaun[['No', 'Yes']]
cross_jaun.plot(kind='bar', stacked=True, ax=axes[1, 0], color=['#2ecc71', '#e74c3c'], edgecolor='white')
axes[1, 0].set_title('3. Tỷ lệ Nguy cơ theo Vàng da sơ sinh', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Từng bị Vàng da sơ sinh?')
axes[1, 0].set_ylabel('Tỷ lệ phần trăm (%)')
axes[1, 0].tick_params(axis='x', rotation=0)

for c in axes[1, 0].containers:
    labels = [f'{w:.1f}%' if w > 0 else '' for w in c.datavalues]
    axes[1, 0].bar_label(c, labels=labels, label_type='center', color='white', fontweight='bold')

# ==========================================
# 4. BIỂU ĐỒ DI TRUYỀN (FAMILY_MEM_WITH_ASD) - Hàng 1, Cột 1
# ==========================================
cross_fam = pd.crosstab(df['Family_mem_with_ASD'], df['Class'], normalize='index') * 100
cross_fam = cross_fam[['No', 'Yes']]
cross_fam.plot(kind='bar', stacked=True, ax=axes[1, 1], color=['#2ecc71', '#e74c3c'], edgecolor='white')
axes[1, 1].set_title('4. Tỷ lệ Nguy cơ theo Tiền sử Gia đình', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Gia đình có người mắc Tự kỷ?')
axes[1, 1].set_ylabel('Tỷ lệ phần trăm (%)')
axes[1, 1].tick_params(axis='x', rotation=0)

for c in axes[1, 1].containers:
    labels = [f'{w:.1f}%' if w > 0 else '' for w in c.datavalues]
    axes[1, 1].bar_label(c, labels=labels, label_type='center', color='white', fontweight='bold')

# Dọn dẹp Legend thừa, chỉ giữ lại 1 cái chung cho đẹp
axes[0,0].get_legend().remove()
axes[0,1].get_legend().remove()
axes[1,0].get_legend().remove()
axes[1,1].legend(title='Cảnh báo (Class)', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()


