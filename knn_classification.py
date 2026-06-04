import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, roc_auc_score

# 1. LOAD DỮ LIỆU VÀ XỬ LÝ RÒ RỈ (Data Leakage)
data = pd.read_csv("Toddler Autism dataset July 2018.csv")

# Đổi tên biến mục tiêu cho gọn
data.rename(columns={'Class/ASD Traits ': 'Class'}, inplace=True)

# LƯU Ý SỐNG CÒN: Phải drop 'Qchat-10-Score' vì nó là tổng điểm sinh ra trực tiếp biến Class
data = data.drop(columns=['Case_No', 'Qchat-10-Score'], errors='ignore')

# Chuyển đổi biến mục tiêu sang Nhị phân (1: Nguy cơ, 0: An toàn)
target = "Class"
data[target] = data[target].apply(lambda x: 1 if x == 'Yes' else 0)

x = data.drop(target, axis=1)
y = data[target]

# 2. TRAIN/TEST SPLIT
# Stratify=y đảm bảo tỷ lệ Yes/No ở tập Train và Test là giống nhau
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# 3. PHÂN LOẠI CÁC CỘT ĐẶC TRƯNG
# Khai báo các cột phân loại dạng chữ (Cần One-Hot Encoding)
categorical_cols = ["Sex", "Ethnicity", "Jaundice", "Family_mem_with_ASD", "Who completed the test"]
# Các cột còn lại (Tuổi Age_Mons và 10 câu hỏi A1-A10) là dạng số (Cần Chuẩn hóa StandardScaler)
numerical_cols = [col for col in x.columns if col not in categorical_cols]

# 4. PREPROCESSING (Tiền xử lý)
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols) # Cực kỳ quan trọng cho thuật toán k-NN
    ]
)

# 5. PIPELINE VỚI MÔ HÌNH K-NN
# KNeighborsClassifier
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=11, weights='distance', metric='euclidean'))
])

# 6. TRAIN & DỰ ĐOÁN
model.fit(x_train, y_train)
y_predict = model.predict(x_test)

# 7. ĐÁNH GIÁ MÔ HÌNH
print("=== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH K-NN CHUẨN (K=11) ===")
print(classification_report(y_test, y_predict))
print(f"ROC-AUC Score: {roc_auc_score(y_test, model.predict_proba(x_test)[:,1]):.4f}\n")


# =========================================================
# TUNING (TỐI ƯU HÓA HYPERPARAMETERS BẰNG GRID SEARCH CV)
# =========================================================

# print("=== TIẾN HÀNH TÌM KIẾM THAM SỐ TỐI ƯU (GRID SEARCH) ===")
# params = {
#     "classifier__n_neighbors": [3, 5, 7, 9, 11, 15],          # Tìm K tốt nhất (chỉ chọn số lẻ để tránh hòa phiếu)
#     "classifier__weights": ["uniform", "distance"],           # Có đánh trọng số theo khoảng cách không?
#     "classifier__metric": ["euclidean", "manhattan"]          # Cách đo khoảng cách
# }
#
# grid_search = GridSearchCV(estimator=model, param_grid=params, cv=5, scoring="roc_auc", verbose=1)
# grid_search.fit(x_train, y_train)
#
# print(f"Tham số tốt nhất: {grid_search.best_params_}")
# print(f"ROC-AUC tốt nhất (Cross-Validation): {grid_search.best_score_:.4f}")
#
# # Đánh giá lại mô hình tốt nhất trên tập Test
# best_model = grid_search.best_estimator_
# print(f"ROC-AUC trên Test Set: {roc_auc_score(y_test, best_model.predict_proba(x_test)[:,1]):.4f}")
