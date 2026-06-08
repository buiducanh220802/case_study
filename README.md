# 🧠 Cảnh báo sớm rủi ro Tự kỷ ở trẻ nhỏ (Toddler Autism Screening)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0%2B-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Wrangling-yellow?style=for-the-badge&logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

> **Môn học:** Khoa học Dữ liệu (Data Science) - Trường Đại học Công nghệ, ĐHQGHN (UET)
> 
> **Mục tiêu:** Xây dựng hệ thống học máy hỗ trợ sàng lọc y tế tuyến đầu, kết hợp đánh giá thực chứng bằng thống kê suy diễn.

---
## 👥 Đội ngũ thực hiện (Team Members & Contributions)

| STT | Họ và tên | Tỷ lệ đóng góp | Vai trò phân công |
| :---: | :--- | :---: | :--- |
| 1 | **Bùi Đức Anh** | `80%` | Trưởng nhóm, Xây dựng mô hình Học máy, Phân tích thống kê & Báo cáo |
| 2 | **Trương Việt Anh** | `20%` | Thành viên, Hỗ trợ Tiền xử lý dữ liệu (EDA) & Trực quan hóa |

---

*(Tỷ lệ đóng góp được thống nhất và đánh giá dựa trên khối lượng công việc thực tế của dự án).*
## 📌 1. Tổng quan Dự án (Project Overview)
Dự án này là một Case Study Khoa học Dữ liệu ứng dụng toàn diện (End-to-End) nhằm xây dựng hệ thống **Cảnh báo sớm rủi ro Tự kỷ ở trẻ nhỏ (12-36 tháng tuổi)**. 

Thay vì chỉ áp dụng Machine Learning một cách máy móc, dự án kết hợp chặt chẽ giữa **Khám phá Dữ liệu (EDA)**, **Thống kê Suy diễn (A/B Testing, Chi-Square)** và **Học máy (k-NN Pipeline)** để giải thích tính nhân quả và đảm bảo độ tin cậy lâm sàng của một mô hình y tế.

---

## 📊 2. Mô tả Dữ liệu (Dataset)
* **Nguồn:** Kaggle (Dựa trên công cụ sàng lọc lâm sàng Q-Chat-10 của Fadi Fayez Thabtah).
* **Quy mô:** ~1.054 mẫu, 18 đặc trưng.
* **Đặc trưng cốt lõi:**
  * **Hành vi:** 10 câu hỏi đánh giá dạng nhị phân (`A1` đến `A10`).
  * **Nhân khẩu & Y tế:** Tuổi (`Age_Mons`), Giới tính (`Sex`), Vàng da sơ sinh (`Jaundice`), Tiền sử gia đình (`Family_mem_with_ASD`).
* ⚠️ **Xử lý Chống rò rỉ dữ liệu (Data Leakage):** Biến `Qchat-10-Score` (tổng điểm) đã bị loại bỏ hoàn toàn trước khi huấn luyện để ép thuật toán tự học quy luật từ các dấu hiệu gốc thay vì "học vẹt" quy tắc cộng điểm.

## 🚀 3. Luồng thực thi (Workflow)
Dự án được triển khai qua 3 giai đoạn phân tích chuyên sâu:

1. **Khám phá Dữ liệu (EDA):** Trực quan hóa dữ liệu bằng `Radar Chart`, `Heatmap` và `Bar Chart` để tìm ra "Dấu vân tay hành vi" (Behavioral Fingerprints).
2. **Thống kê Suy diễn (Statistical Inference):**
   * Áp dụng **Permutation Test** (Mô phỏng 5000 lần) để kiểm định A/B các yếu tố nhân khẩu học.
   * Áp dụng **Chi-Square Test of Independence** để đánh giá sức mạnh phân loại thực sự của 10 hành vi.
4. **Machine Learning Pipeline:** Xây dựng mô hình phân lớp chuẩn công nghiệp sử dụng `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) kết hợp thuật toán `KNeighborsClassifier`.

---

## 💡 4. Kết luận phân tích (Key Insights)

### 🩺 Rủi ro Nhân khẩu học & Y tế (RQ1)
* Bằng Permutation Test ($p-value < 0.05$), nghiên cứu xác nhận **Bé trai** và trẻ có tiền sử **Vàng da sơ sinh** là nhóm có nguy cơ cao nhất.
* Bất ngờ: **Tiền sử gia đình (Di truyền)** không cho thấy sự khác biệt mang ý nghĩa thống kê trong tập dữ liệu này ($p-value = 0.7056$).

### 🧩 Dấu vân tay Hành vi: EDA vs. Thống kê (RQ2)
* Mặc dù trực quan hóa EDA cho thấy **A7** (Thiếu đồng cảm) xuất hiện nhiều nhất, nhưng kiểm định toán học Chi-bình phương (Chi-Square Test) lại chứng minh **A9** (Không phản ứng khi gọi tên), **A6** (Không theo dõi ánh mắt) và **A5** (Chơi rập khuôn) mới là những dấu hiệu có sức mạnh phân loại sắc bén nhất.
* Sự xuất hiện của lỗi A9 ở một đứa trẻ mang lại một tín hiệu chẩn đoán gần như tuyệt đối (Discriminative Power cao nhất).

---

## ⚙️ 5. Hiệu suất Mô hình Học máy (Model Performance)
Mô hình **k-Nearest Neighbors (K=11, weights='distance')** được lựa chọn vì tính tương đồng với tư duy "Hội chẩn y khoa" (Tìm kiếm các hồ sơ bệnh án có khoảng cách hình học gần nhất). 

*Lưu ý: Áp dụng `StandardScaler` là thao tác bắt buộc để biến Tuổi (đo bằng tháng) không lấn át trọng số của biến Hành vi (đo bằng 0/1).*

**Kết quả đánh giá trên Test Set (20% dữ liệu ẩn):**
* 🏆 **ROC-AUC Score:** `99.60%` (Khả năng phân tách và xếp hạng rủi ro xuất sắc).
* 🛡️ **Precision (Lớp Nguy cơ):** `100%` $\rightarrow$ **Không có báo động giả (False Positive = 0)**. Đảm bảo phụ huynh không bị hoang mang bởi các kết luận sai lệch.
* 🚨 **Recall (Lớp Nguy cơ):** `97%` $\rightarrow$ Bắt trúng 97% số ca mắc bệnh, hạn chế tối đa việc bỏ sót bệnh nhi, bảo vệ "giai đoạn vàng" để can thiệp y tế.

---

## ⚠️ 6. Giới hạn của nghiên cứu (Limitations)
1. **Self-reported Bias (Sai số tự báo cáo):** Dữ liệu thu thập qua App di động do phụ huynh tự đánh giá. Rất dễ bị ảnh hưởng bởi tâm lý chủ quan (quá lo lắng hoặc chối bỏ), thiếu sự quan sát chuyên môn từ bác sĩ nhi khoa.
2. **Screening $\neq$ Diagnosis (Sàng lọc không thay thế Chẩn đoán):** Hệ thống này chỉ đóng vai trò là "Công cụ cảnh báo sớm", tuyệt đối không được dùng để thay thế kết luận chẩn đoán lâm sàng.
3. **Sampling Bias (Lỗi chọn mẫu):** Dữ liệu mất cân bằng nghiêm trọng về giới tính (Nam áp đảo Nữ). Cần thử nghiệm chéo trên các tập dữ liệu bệnh viện lớn hơn để bao quát đa dạng sắc tộc và giới tính.

---
