Đoạn 1: 
    - KOA là một bệnh lý khớp mạn tính phổ biến, thuộc nhóm nguyên nhân hàng đầu gây khuyết tật ở người cao tuổi (Hunter và Bierma-Zeinstra, 2019).
    - Theo một thống kê năm 2023 của WHO, dự kiến sẽ chạm mốc gần 1 tỷ người trên toàn cầu vào năm 2050 do tác động của già hóa dân số, tỉ lệ béo phì và chấn thương. 
    - Chẩn đoán ảnh MRI giữ vai trò then chốt trong quá trình đánh giá KOA ở giai đoạn sớm (Roemer et al., 2014).
    - Việc đọc ảnh MRI đòi hỏi chuyên môn cao, tốn nhiều thời gian và dễ phát sinh sự thiếu đồng nhất.

Đoạn 2:
    - Sự ra đời các giải pháp học sâu trên ảnh MRI nhằm hỗ trợ tự động hóa chẩn đoán KOA.
    - CNN 3D có inductive bias, rất phù hợp với dữ liệu lâm sàng vì dấu hiệu bệnh lý thường tinh vi và phân bố cục bộ gần nhau. 
    - ViT có ở cơ chế self-attention, cho phép các patch ở xa nhau trao đổi thông tin, nắm bắt ngữ cảnh toàn cục. 
    - Trước đây, ViT gặp trở ngại lớn do pretrained chủ yếu học trên ảnh tự nhiên 2D. 
    - Sự ra đời của các pretrained model trên dữ liệu y khoa 3D như 3DINO mở ra nền tảng biểu diễn 3D.
    - Tuy nhiên, vẫn tồn tại hai rào cản lớn: (1) full fine-tuning đòi hỏi chi phí tính toán rất cao và dễ overfit; (2) thiếu inductive bias để nắm bắt các biến đổi giải phẫu tinh vi ở vùng lân cận.

Đoạn 3:
    - Đề xuất EViKO, một PEFT framework trên backbone 3DINO.
    - Nhằm bổ sung inductive bias vào hai thời điểm trọng yếu là trước và sau khối MHSA, EViKO bố trí hai nhánh adapter CNN 3D độc lập: nhánh trước tinh chỉnh đặc trưng theo channel, nhánh sau tinh chỉnh đặc trưng theo spatial. 
    - Để các chi tiết ở tầng nông không bị suy hao dần khi đi sâu vào mạng, EViKO thiết kế mô-đun DenseBus vận hành song song với hai luồng adapter, chúng tôi gọi sự kết hợp này là Dense Adapter.
    - EViKO phối hợp 2 Dense Adapter với cơ chế VPT, chèn các prompt token học được trực tiếp vào MHSA, giúp điều hướng khối MHSA đóng băng khai thác đặc trưng theo ngữ nghĩa bệnh lý.
    - Để hiệu quả hơn nữa, EViKO mở rộng prompt bằng kỹ thuật prompt thị giác nhận biết phân phối, mỗi một prompt được neo trực tiếp và tối ưu riêng cho từng cấp độ KL.

Đoạn 4:
    - Để tránh so sánh một pretrained 3D với các mạng CNN khởi tạo ngẫu nhiên, chúng tôi xây dựng quy trình SSL cho CNN ngay trên miền dữ liệu MRI khớp gối. 
    - Method SSL được chọn cho các thí nghiệm là contrastive learning theo phong cách MoCo v2.
    - Ngoài ra, các mô hình đơn lẻ CNN 3D, ViT PEFT tiếp cận dữ liệu dưới những thiên kiến rất khác biệt. 
    - Dietterich đã chỉ ra rằng ensemble learning có thể khai thác các mô hình thành phần để bù trừ sai số. 
    - Chúng tôi tiến hành khảo sát có hệ thống tính bổ trợ dự đoán giữa 8 mô hình thuộc 2 nhóm CNN FFT, ViT PEFT, kiểm định xem liệu sự khác biệt về không gian biểu diễn có thực sự khắc phục “điểm mù” của từng mô hình hay không.

Contribution:
    1. Đề xuất PEFT framework EViKO cho phân độ thoái hóa khớp gối trên MRI 3D hyrid dense adapter với visual prompt.
    2. Thiết kế quy trình SSL pretraining cho CNN 3D và khung đánh giá đối chứng công bằng, đa seed.
    3. Khảo sát về tính đa dạng và bổ trợ dự đoán giữa các họ kiến trúc thông qua ensemble learning. 