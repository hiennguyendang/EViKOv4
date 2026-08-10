import shutil

src = './'
dst = './download'

# shutil.ignore_patterns sẽ lọc và bỏ qua tất cả các file kết thúc bằng .pt
# dirs_exist_ok=True cho phép ghi đè/thêm vào nếu folder ./download đã tồn tại (yêu cầu Python 3.8+)
try:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*.pt'), dirs_exist_ok=True)
    print("Đã copy toàn bộ cấu trúc từ ./output sang ./download (bỏ qua file .pt).")
except Exception as e:
    print(f"Có lỗi xảy ra: {e}")