"""Generate the 8-month (Sep 2026 - Apr 2027) project roadmap Gantt chart
matching the visual style of Figure 7.1 in HK251-DAGD1-182 using PyMuPDF
with embedded Windows Arial TrueType fonts for crisp Vietnamese vector PDF output.
Sized for high legibility at full A4 thesis textwidth.
"""

from pathlib import Path
import pymupdf


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def build_roadmap():
    font_reg_path = r"C:\Windows\Fonts\arial.ttf"
    font_bold_path = r"C:\Windows\Fonts\arialbd.ttf"

    months = [
        ("2026", "Tháng", "9"),
        ("2026", "Tháng", "10"),
        ("2026", "Tháng", "11"),
        ("2026", "Tháng", "12"),
        ("2027", "Tháng", "1"),
        ("2027", "Tháng", "2"),
        ("2027", "Tháng", "3"),
        ("2027", "Tháng", "4"),
    ]
    n_months = len(months)

    # 4 color-coded phases matching the reference PDF pastel palette
    # Month indices: 0=T9/26, 1=T10/26, 2=T11/26, 3=T12/26, 4=T1/27, 5=T2/27, 6=T3/27, 7=T4/27
    phases = [
        {
            "name": ["KHẢO SÁT &", "CHUẨN HÓA"],
            "text_color": hex_to_rgb("#1F4E79"),
            "bar_color": hex_to_rgb("#9DC3E6"),
            "tasks": [
                ("- Khảo sát bài toán KOA & dữ liệu OAI", [0]),
                ("- Chuẩn hóa giao thức & chia theo bệnh nhân", [0]),
                ("- Xác định phạm vi PEFT (GĐ1) & xAI (GĐ2)", [0, 1]),
            ],
        },
        {
            "name": ["PHÁT TRIỂN", "MÔ HÌNH", "(ĐACN)"],
            "text_color": hex_to_rgb("#C00000"),
            "bar_color": hex_to_rgb("#F4B6B6"),
            "tasks": [
                ("- Khảo cứu 3DINO, ViT, SSL (MoCo v2) & PEFT", [0, 1]),
                ("- Thiết kế EViKO (Adapter, DenseBus, DA-VPT)", [1]),
                ("- Thiết kế khung đối chứng & Ensemble Learning", [1, 2]),
                ("- Thực nghiệm đa seed & kiểm định thống kê", [2, 3]),
                ("- Hoàn thiện báo cáo & bảo vệ ĐACN (GĐ1)", [3]),
            ],
        },
        {
            "name": ["PHÂN TÍCH &", "GIẢI THÍCH", "(ĐATN)"],
            "text_color": hex_to_rgb("#548235"),
            "bar_color": hex_to_rgb("#C5E0B4"),
            "tasks": [
                ("- Xây dựng khung xAI 3D & phân tích Prompt (RQ1)", [4]),
                ("- Ablation heatmap Adapter / Generator (RQ2)", [4, 5]),
                ("- Bản đồ chú ý giải phẫu theo KL0–KL4 (RQ3)", [5]),
                ("- Đối chiếu ý nghĩa lâm sàng & y khoa (RQ4)", [5, 6]),
                ("- Thử nghiệm can thiệp che/chèn đặc trưng (RQ5)", [6]),
                ("- Hiện thực giao diện trực quan hóa & giải thích", [6]),
            ],
        },
        {
            "name": ["ĐÁNH GIÁ &", "HOÀN THIỆN"],
            "text_color": hex_to_rgb("#C55A11"),
            "bar_color": hex_to_rgb("#F4B183"),
            "tasks": [
                ("- Kiểm thử tổng hợp & đánh giá định tính xAI", [6, 7]),
                ("- Tối ưu hóa hệ thống & quy trình suy luận", [6, 7]),
                ("- Viết báo cáo ĐATN & tài liệu kỹ thuật", [7]),
                ("- Demo cuối & chuẩn bị slide bảo vệ ĐATN", [7]),
            ],
        },
    ]

    # Compact horizontal geometry + generous row height so text stays large (~8pt+) when scaled to A4 textwidth
    margin = 3.0
    col_phase_w = 92.0
    col_task_w = 248.0
    col_month_w = 34.0
    table_w = col_phase_w + col_task_w + n_months * col_month_w  # 612 pt total

    year_row_h = 20.0
    month_row_h = 26.0
    header_h = year_row_h + month_row_h
    row_h = 21.5
    total_rows = sum(len(p["tasks"]) for p in phases)
    table_h = header_h + total_rows * row_h

    page_w = table_w + 2 * margin
    page_h = table_h + 2 * margin

    doc = pymupdf.open()
    page = doc.new_page(width=page_w, height=page_h)

    # Register embedded fonts
    page.insert_font(fontname="ar", fontfile=font_reg_path)
    page.insert_font(fontname="arb", fontfile=font_bold_path)
    f_reg = pymupdf.Font(fontfile=font_reg_path)
    f_bold = pymupdf.Font(fontfile=font_bold_path)

    x0 = margin
    y0 = margin
    x_task = x0 + col_phase_w
    x_m0 = x_task + col_task_w
    x_end = x0 + table_w

    def draw_centered_text(text, rect_x0, rect_y0, rect_x1, rect_y1, fontsize, fontname, font_obj, color):
        tw = font_obj.text_length(text, fontsize=fontsize)
        tx = rect_x0 + (rect_x1 - rect_x0 - tw) / 2.0
        ty = rect_y0 + (rect_y1 - rect_y0) / 2.0 + fontsize * 0.34
        page.insert_text((tx, ty), text, fontsize=fontsize, fontname=fontname, color=color)

    def draw_left_text(text, tx, rect_y0, rect_y1, fontsize, fontname, color):
        ty = rect_y0 + (rect_y1 - rect_y0) / 2.0 + fontsize * 0.34
        page.insert_text((tx, ty), text, fontsize=fontsize, fontname=fontname, color=color)

    shape = page.new_shape()

    # 1. Header background
    header_rect = pymupdf.Rect(x0, y0, x_end, y0 + header_h)
    shape.draw_rect(header_rect)
    shape.finish(color=None, fill=hex_to_rgb("#EAEAEA"))

    # 2. Task bars
    cur_y = y0 + header_h
    phase_y_bounds = [cur_y]
    task_row_lines = []

    for phase in phases:
        n_tasks = len(phase["tasks"])
        for idx, (_, active_months) in enumerate(phase["tasks"]):
            r_y0 = cur_y + idx * row_h
            r_y1 = r_y0 + row_h
            for m_idx in active_months:
                mx0 = x_m0 + m_idx * col_month_w
                mx1 = mx0 + col_month_w
                shape.draw_rect(pymupdf.Rect(mx0, r_y0, mx1, r_y1))
                shape.finish(color=None, fill=phase["bar_color"])
            if idx < n_tasks - 1:
                task_row_lines.append(r_y1)
        cur_y += n_tasks * row_h
        phase_y_bounds.append(cur_y)

    # 3. Gridlines
    for ry in task_row_lines:
        shape.draw_line((x_task, ry), (x_end, ry))
        shape.finish(color=hex_to_rgb("#BFBFBF"), width=0.6)

    # Header divider between Year row and Month row
    shape.draw_line((x_m0, y0 + year_row_h), (x_end, y0 + year_row_h))
    shape.finish(color=hex_to_rgb("#666666"), width=0.8)

    # Phase boundary horizontal lines
    for idx, by in enumerate(phase_y_bounds):
        lw = 1.05 if idx in (0, len(phase_y_bounds) - 1) else 0.9
        col = hex_to_rgb("#444444") if idx in (0, len(phase_y_bounds) - 1) else hex_to_rgb("#7A7A7A")
        shape.draw_line((x0, by), (x_end, by))
        shape.finish(color=col, width=lw)

    # Top border
    shape.draw_line((x0, y0), (x_end, y0))
    shape.finish(color=hex_to_rgb("#444444"), width=1.05)

    # Vertical lines
    shape.draw_line((x_task, y0 + header_h), (x_task, y0 + table_h))
    shape.finish(color=hex_to_rgb("#666666"), width=0.85)

    shape.draw_line((x_m0, y0), (x_m0, y0 + table_h))
    shape.finish(color=hex_to_rgb("#444444"), width=1.0)

    x_year_split = x_m0 + 4 * col_month_w
    shape.draw_line((x_year_split, y0), (x_year_split, y0 + table_h))
    shape.finish(color=hex_to_rgb("#444444"), width=1.0)

    for i in range(1, n_months):
        if i == 4:
            continue
        xm = x_m0 + i * col_month_w
        shape.draw_line((xm, y0 + year_row_h), (xm, y0 + table_h))
        shape.finish(color=hex_to_rgb("#999999"), width=0.65)

    shape.draw_line((x0, y0), (x0, y0 + table_h))
    shape.finish(color=hex_to_rgb("#777777"), width=0.8)
    shape.draw_line((x_end, y0), (x_end, y0 + table_h))
    shape.finish(color=hex_to_rgb("#777777"), width=0.8)

    shape.commit()

    # 4. Texts
    dark = hex_to_rgb("#1A1A1A")
    draw_centered_text("CHI TIẾT CÔNG VIỆC", x0, y0, x_m0, y0 + header_h, 11.2, "arb", f_bold, dark)
    draw_centered_text("2026", x_m0, y0, x_year_split, y0 + year_row_h, 11.0, "arb", f_bold, dark)
    draw_centered_text("2027", x_year_split, y0, x_end, y0 + year_row_h, 11.0, "arb", f_bold, dark)

    for i, (_, m_top, m_num) in enumerate(months):
        mx0 = x_m0 + i * col_month_w
        mx1 = mx0 + col_month_w
        draw_centered_text(m_top, mx0, y0 + year_row_h + 1.5, mx1, y0 + year_row_h + 13.5, 9.0, "arb", f_bold, dark)
        draw_centered_text(m_num, mx0, y0 + year_row_h + 13.0, mx1, y0 + header_h - 1.0, 9.6, "arb", f_bold, dark)

    cur_y = y0 + header_h
    for phase in phases:
        n_tasks = len(phase["tasks"])
        p_y0 = cur_y
        p_y1 = cur_y + n_tasks * row_h

        lines = phase["name"]
        fs_phase = 9.6
        line_gap = 12.2
        block_h = (len(lines) - 1) * line_gap
        mid_y = (p_y0 + p_y1) / 2.0
        start_y = mid_y - block_h / 2.0 + fs_phase * 0.34
        for li, line in enumerate(lines):
            page.insert_text(
                (x0 + 6.0, start_y + li * line_gap),
                line,
                fontsize=fs_phase,
                fontname="arb",
                color=phase["text_color"],
            )

        for idx, (task_label, _) in enumerate(phase["tasks"]):
            r_y0 = cur_y + idx * row_h
            r_y1 = r_y0 + row_h
            draw_left_text(task_label, x_task + 6.0, r_y0, r_y1, 9.6, "ar", phase["text_color"])

        cur_y = p_y1

    out_dir = Path(__file__).resolve().parent / "graphics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "project_roadmap.pdf"
    png_path = out_dir / "project_roadmap_preview.png"

    doc.save(str(pdf_path), garbage=4, deflate=True)
    pix = page.get_pixmap(dpi=220)
    pix.save(str(png_path))
    doc.close()

    print(f"Saved vector PDF: {pdf_path} ({page_w:.0f}x{page_h:.0f} pt)")
    print(f"Saved preview PNG: {png_path}")


if __name__ == "__main__":
    build_roadmap()
