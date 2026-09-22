import os
import time
import re
from pathlib import Path

# ==========================================
# THIẾT LẬP BIỂU THỨC CHÍNH QUY (REGEX)
# ==========================================
# Pattern này dùng để lọc 2 trường hợp cần loại bỏ:
# 1. E theo sau là số từ 1 đến 30, rồi đến [train] hoặc [val] (Ví dụ: E15[train], E[20][val])
# 2. Hoặc chứa đúng chữ [test]
regex_string = r"E\[?(?:[1-9]|[1-2][0-9]|30)\]?\[(?:train|val)\]|\[test\]"
EXCLUDE_PATTERN = re.compile(regex_string)

def sync_train_logs(input_folder, output_folder):
    """
    Hàm đọc các file .log từ input_folder, LOẠI BỎ các dòng khớp với pattern,
    LOẠI BỎ các dòng trống và lưu sang file cùng tên ở output_folder.
    """
    # Đảm bảo thư mục đầu ra đã tồn tại, nếu chưa thì tạo mới (.results)
    Path(output_folder).mkdir(parents=True, exist_ok=True)

    # Lấy danh sách tất cả các file .log trong thư mục đầu vào
    log_files = Path(input_folder).glob("*.log")
    
    count_files = 0
    for input_path in log_files:
        count_files += 1
        output_path = Path(output_folder) / input_path.name

        try:
            with open(input_path, 'r', encoding='utf-8') as infile, \
                 open(output_path, 'w', encoding='utf-8') as outfile:
                
                for line in infile:
                    # 1. Kiểm tra nếu dòng trống (hoặc chỉ chứa dấu cách, xuống dòng) thì bỏ qua
                    if not line.strip():
                        continue
                        
                    # 2. Kiểm tra nếu dòng khớp với pattern loại trừ (E1-30[train/val] hoặc [test]) thì bỏ qua
                    if EXCLUDE_PATTERN.search(line):
                        continue
                    
                    # Nếu vượt qua cả 2 điều kiện trên thì ghi dòng đó vào file kết quả
                    outfile.write(line)
                        
            print(f"  -> Đã đồng bộ và lọc: {input_path.name}")
        except Exception as e:
            print(f"  -> Lỗi khi xử lý file {input_path.name}: {e}")
            
    if count_files == 0:
        print("  -> Không tìm thấy file .log nào trong thư mục input.")

if __name__ == "__main__":
    # 1. Đường dẫn thư mục chính xác của bạn
    INPUT_DIR = "/network-volume/hungph-data/evk/output/server_compare"   
    OUTPUT_DIR = "/network-volume/hungph-data/evk/output/log" 
    
    # 2. Thời gian chờ giữa mỗi lần sync (10 phút = 600 giây)
    SYNC_INTERVAL = 10 * 60  

    print(f"Bắt đầu chương trình đồng bộ log mỗi {SYNC_INTERVAL//60} phút...")
    print(f"Thư mục gốc: {INPUT_DIR}")
    print(f"Thư mục đích: {OUTPUT_DIR}")
    
    while True:
        current_time = time.strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n[{current_time}] Đang tiến hành quét và lọc log...")
        
        # Gọi hàm xử lý
        sync_train_logs(INPUT_DIR, OUTPUT_DIR)
        
        print(f"Hoàn tất! Hệ thống sẽ ngủ {SYNC_INTERVAL//60} phút trước lần quét tiếp theo.")
        time.sleep(SYNC_INTERVAL)