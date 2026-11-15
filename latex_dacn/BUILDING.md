# Build báo cáo

Từ thư mục gốc repository, chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\latex_dacn\build_report.ps1
```

Script cần `pdflatex` và `bibtex` có trong `PATH` (đã kiểm tra với MiKTeX). PDF cuối được ghi ở `latex_dacn/main.pdf`; toàn bộ file trung gian được ghi trong `latex_dacn/build/`. Thư mục `build/` đã được loại khỏi Git. Bibliography dùng `unsrtnat`, nên citation được đánh số theo lần xuất hiện đầu tiên xuyên suốt các chương và phụ lục; danh mục tài liệu tham khảo theo cùng thứ tự đó.
