import shutil
import subprocess
import os

print("=== BẮT ĐẦU QUÁ TRÌNH TỰ ĐỘNG LỌC, NÉN VÀ UPLOAD ===")

# ==========================================
# BƯỚC 1: COPY VÀ BỎ QUA FILE TRỌNG SỐ (.PT, .PTH)
# ==========================================
src = './'
dst = './download'
print(f"\n[1/3] Đang lọc và copy từ '{src}' sang '{dst}'...")

# shutil.ignore_patterns sẽ lọc và bỏ qua trọng số, môi trường ảo
# và chính thư mục đích để tránh copy lồng download/download.
# dirs_exist_ok=True cho phép ghi đè/thêm vào nếu folder ./download đã tồn tại
ignore = shutil.ignore_patterns(
    '*.pt',
    '*.pth',
    '.venv',
    os.path.basename(os.path.normpath(dst)),
)

try:
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)
    print("✅ Đã copy toàn bộ cấu trúc sang ./download (bỏ qua .pt, .pth và .venv).")
except Exception as e:
    print(f"❌ Có lỗi xảy ra ở Bước 1: {e}")


# ==========================================
# BƯỚC 2: NÉN THƯ MỤC THÀNH FILE .TAR.GZ
# ==========================================
# Tên file nén muốn tạo ra (không cần ghi phần mở rộng .tar.gz)
archive_name = './download_backup'
folder_to_compress = './download'
print(f"\n[2/3] Đang nén thư mục '{folder_to_compress}'...")

# 'gztar' là định dạng tạo ra file .tar.gz
try:
    shutil.make_archive(archive_name, 'gztar', root_dir='.', base_dir='download')
    print(f"✅ Đã nén thành công thư mục thành file: {archive_name}.tar.gz")
except Exception as e:
    print(f"❌ Có lỗi xảy ra trong quá trình nén: {e}")


# # ==========================================
# # BƯỚC 3: UPLOAD LÊN GOOGLE DRIVE BẰNG RCLONE
# # ==========================================
# print("\n[3/3] Bắt đầu đẩy lên Google Drive...")

# file_can_up = "/network-volume/hungph-data/evk/download_backup.tar.gz"

# # Kiểm tra xem file có tồn tại không trước khi up
# if os.path.exists(file_can_up):
#     # Lệnh rclone: copy [đường_dẫn_file] [tên_cấu_hình]:[tên_thư_mục_trên_drive]
#     # Train_Backup là tên thư mục nó sẽ tự tạo trên Drive của bạn.
#     upload_cmd = f"rclone copy {file_can_up} dhint:Train_Backup --progress"

#     # Thực thi lệnh đẩy lên cloud
#     try:
#         subprocess.run(upload_cmd, shell=True, check=True)
#         print("🚀 Đã upload thành công lên Google Drive!")

#         # (Tùy chọn) Xóa file và thư mục tạm trên server cho nhẹ bộ nhớ nếu muốn
#         # os.remove(file_can_up)
#         # shutil.rmtree('./download')

#     except subprocess.CalledProcessError as e:
#         print(f"❌ Có lỗi khi upload rclone: {e}")
# else:
#     print(f"❌ Không tìm thấy file {file_can_up} để upload.")

print("\n=== HOÀN TẤT QUÁ TRÌNH ===")
