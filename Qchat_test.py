import pandas as pd
from scipy.stats import chi2_contingency
import os


def run_chi_square_analysis(file_path):
    """
    Hàm đọc dữ liệu và chạy kiểm định Chi-Square cho 10 biến hành vi (Q-Chat-10).
    """
    if not os.path.exists(file_path):
        print(f"Lỗi: Không tìm thấy file dữ liệu '{file_path}'.")
        print("Vui lòng đảm bảo file CSV nằm cùng thư mục với script này, hoặc sửa lại DATASET_PATH.")
        return

    # 1. Đọc dữ liệu
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Lỗi khi đọc file: {e}")
        return

    # 2. Xử lý tên cột mục tiêu (để đồng nhất với code)
    if 'Class/ASD Traits ' in df.columns:
        df.rename(columns={'Class/ASD Traits ': 'Class'}, inplace=True)
    elif 'Class/ASD' in df.columns:
        df.rename(columns={'Class/ASD': 'Class'}, inplace=True)

    if 'Class' not in df.columns:
        print("Lỗi: Không tìm thấy cột biến mục tiêu (Class/ASD). Vui lòng kiểm tra lại dataset.")
        return

    # 3. Xác định 10 cột hành vi (A1 đến A10)
    a_cols = [f'A{i}' for i in range(1, 11)]

    # Nếu tên cột có hậu tố (như A1_Score), tự động tìm và cập nhật
    if not all(col in df.columns for col in a_cols):
        a_cols = [col for col in df.columns if col.startswith('A') and col != 'Age_Mons'][:10]

    if not a_cols:
        print("Lỗi: Không tìm thấy các cột hành vi (A1-A10).")
        return

    print(f"Đang phân tích dữ liệu trên {len(df)} mẫu và {len(a_cols)} hành vi...")

    # 4. Thực hiện Kiểm định Chi-Square
    chi2_results = []

    for col in a_cols:
        # Lập bảng chéo đếm số lượng giữa Từng hành vi và Biến mục tiêu (Class)
        contingency_table = pd.crosstab(df[col], df['Class'])

        # Tính toán Chi-Square
        chi2_stat, p_val, dof, expected = chi2_contingency(contingency_table)
        chi2_results.append({
            'Hành vi': col,
            'Điểm Chi-Square': round(chi2_stat, 2),
            'p-value': p_val
        })

    # 5. Tạo bảng xếp hạng và sắp xếp theo Điểm Chi-Square giảm dần
    df_chi2 = pd.DataFrame(chi2_results).sort_values(by='Điểm Chi-Square', ascending=False)

    # 6. In kết quả ra màn hình
    print("\n" + "=" * 50)
    print("=== BẢNG XẾP HẠNG SỨC MẠNH PHÂN LOẠI (CHI-SQUARE) ===")
    print("=" * 50)
    print(df_chi2.head(5).to_string(index=False))  # In ra Top 5

    print("\n=== KẾT QUẢ ĐẦY ĐỦ (10 CÂU HỎI) ===")
    print(df_chi2.to_string(index=False))

    # 7. Xuất file báo cáo dạng CSV
    output_csv = "ChiSquare_Report.csv"
    df_chi2.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"\n[INFO] Đã lưu báo cáo đầy đủ vào file: {output_csv}")


if __name__ == "__main__":
    # Thay đổi tên file tại đây cho khớp với dataset thực tế của bạn
    DATASET_PATH = "Toddler Autism dataset July 2018.csv"

    run_chi_square_analysis(DATASET_PATH)