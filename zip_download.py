import shutil

# Tên file nén muốn tạo ra (không cần ghi phần mở rộng .tar.gz, thư viện sẽ tự thêm)
archive_name = './download_backup'

# Thư mục mà bạn muốn nén
folder_to_compress = './download'

# 'gztar' là định dạng tạo ra file .tar.gz
try:
    shutil.make_archive(archive_name, 'gztar', root_dir='.', base_dir='download')
    print(f"Đã nén thành công thư mục thành file: {archive_name}.tar.gz")
except Exception as e:
    print(f"Có lỗi xảy ra trong quá trình nén: {e}")