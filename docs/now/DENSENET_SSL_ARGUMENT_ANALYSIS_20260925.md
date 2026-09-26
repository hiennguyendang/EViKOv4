# Phan tich luan diem DenseNet SSL - 2026-09-25

## 1. Luan diem cot loi cua anh Hung

Ket qua DenseNet121 train from scratch dang tao ra mot baseline CNN rat manh.
Trong khi do, nhanh 3DINO/ViT cua EViKO su dung backbone pretrained, dac biet
3DINO duoc pretrain ngoai tap downstream va chi train mot phan nho tham so.
Vi vay, neu chi so sanh EViKO voi DenseNet random initialization, reviewer co
the noi rang ket qua dang tron lan nhieu yeu to:

- loi the den tu pretrained representation;
- loi the den tu native 3D/domain pretraining;
- kich thuoc backbone va so tham so;
- kha nang adaptation (full fine-tuning so voi PEFT);
- thiet ke adapter/prompt cua EViKO.

Y tuong cua anh Hung la tao them mot doi thu CNN duoc su dung hop ly hon: pretrain
DenseNet bang contrastive learning tren MRI train, sau do danh gia no o downstream
bang ca frozen backbone/linear probe va supervised fine-tuning. Truoc mat chi
thu DenseNet vi day la CNN dang canh tranh truc tiep voi ket qua cua EViKO.

Day la mot sensitivity analysis ve loi the pretraining, khong phai bang chung rang
contrastive learning se lam DenseNet yeu di.

## 2. Vi sao luan diem nay hop ly

### 2.1. Reviewer co the bat dung vao confound pretraining

Mot so sanh kieu:

```text
3DINO: pretrained native 3D + adapter/prompt + head
DenseNet: random initialization + full fine-tuning
```

khong cho phep ket luan sach rang thiet ke cua EViKO tot hon DenseNet. Neu
DenseNet SSL van thua, ket luan ve backbone/adaptation cua EViKO se thuyet phuc
hon so voi viec chi danh bai DenseNet random.

### 2.2. Hai downstream che do tra loi hai cau hoi khac nhau

- **Linear probe / frozen backbone:** representation sau contrastive pretraining
  co tu than da huu ich cho KL classification khong? Run nay gan hon voi tinh
  than frozen-backbone cua nhanh PEFT.
- **Full fine-tuning tu SSL initialization:** neu cho DenseNet su dung day du
  gradient supervised, tran nang luc accuracy cua CNN sau pretraining la bao
  nhieu? Run nay la doi thu manh hon cho claim ve performance.

Neu chi thang linear probe nhung thua full fine-tuning, EViKO co the claim ve
hieu qua tham so/frozen adaptation, nhung khong nen claim vuot CNN ve accuracy
tuyet doi.

### 2.3. Thu DenseNet truoc la mot pilot hop ly

Khong can thay doi ngay toan bo queue CNN. DenseNet dang la baseline manh nhat,
nen pilot nay cho biet:

- SSL co thuc su thay doi vi tri DenseNet hay khong;
- contrastive objective va augmentation co phu hop voi MRI khong;
- chi phi pretraining co chap nhan duoc khong;
- co can ap dung cung cach cho ResNet/MobileNet/EfficientNet hay khong.

## 3. Diem khong nen hieu qua muc

### 3.1. "Khong beat DenseNet thi contribution vo nghia" la qua manh

Contribution khong bat buoc phai co Accuracy cao hon moi baseline. EViKO van co
the dong gop ve:

- PEFT voi backbone frozen;
- it trainable parameters hon full fine-tuning;
- native 3D/domain pretrained representation;
- hieu qua khi du lieu co nhan it;
- kha nang context/prompt va cac phan tich diagnostically meaningful.

Tuy nhien, neu EViKO chi beat DenseNet random ma thua ca DenseNet SSL, thi pham
vi claim phai thu hep: khong duoc noi EViKO vuot baseline CNN manh nhat.

### 3.2. "Nerf DenseNet" khong phai la muc tieu khoa hoc hop le

Contrastive pretraining co the lam DenseNet manh hon, yeu hon, hoac khong doi.
Khong duoc chon objective, epoch, augmentation hay checkpoint de lam baseline
yeu di. Can dung mot protocol hop ly va bao cao ca:

- DenseNet random initialization;
- DenseNet SSL + linear probe;
- DenseNet SSL + full fine-tuning.

Neu SSL lam ket qua giam, do la finding ve mismatch giua objective SSL va nhiem
vu KL, khong phai ly do de loai bo baseline scratch.

### 3.3. SSL DenseNet chua tao ra pretraining parity hoan toan voi 3DINO

3DINO duoc pretrain tren mot corpus native 3D lon hon va co the co du lieu MRI
gan mien. DenseNet SSL tren 5,698 mau train la pretraining trong mien nhung nho
hon rat nhieu. Hai ben se van khac nhau ve:

- kich thuoc va tap du lieu pretraining;
- domain va diversity;
- so step/compute;
- kien truc va so tham so;
- muc do trainable trong downstream.

Vi vay, thi nghiem nay giam mot confound quan trong nhung khong phai causal
ablation hoan hao. Paper phai ghi ro nguon pretraining, data access va compute.

## 4. Dieu can dinh nghia ro truoc khi chay

Cum "frozen roi fine-tuning" khong phai mot che do duy nhat:

1. Contrastive pretraining: encoder duoc train bang view pair, khong dung nhan.
2. Linear probe: freeze encoder, chi train classifier head.
3. Full fine-tuning: mo encoder va train supervised tu checkpoint SSL.

Linear probe va full fine-tuning khong nen bi goi chung la mot run. Run linear
probe do chat luong representation; run full fine-tuning do tran nang luc cua
model sau pretraining.

Contrastive pretraining nen chi dung split `train`, khong dung anh/nhan cua
`val` va `test` de chon checkpoint. Neu dung toan bo MRI khong nhan de SSL,
phai ghi ro day la transductive/semi-supervised setting, khong phai protocol
train-only hien tai.

## 5. Cach doc ket qua

| Ket qua | Dien giai dung |
|---|---|
| EViKO > scratch va > SSL-linear nhung < SSL-full | Loi the chinh la PEFT/frozen efficiency, chua vuot CNN ve accuracy |
| EViKO > ca ba DenseNet | Claim manh hon: vuot ca CNN scratch va CNN da duoc SSL/pretrained hop ly |
| SSL-linear > scratch | Representation MRI tu SSL co gia tri; baseline scratch truoc day bi yeu do initialization |
| SSL-linear < scratch, SSL-full > scratch | SSL representation khong tu than tot, nhung lam khoi tao supervised tot hon |
| Ca SSL-linear va SSL-full < scratch | Co the objective/augmentation/data scale khong phu hop; khong duoc ket luan CNN SSL vo ich |

## 6. Ket luan

Hat nhan cua anh Hung la dung: khong nen de claim cua EViKO dua tren mot doi
thu CNN co initialization yeu hon mot cach vo tinh. Lam DenseNet SSL la cach
thuc te de kiem tra do ben vung cua ket qua, va viec chay ca linear probe lan
full fine-tuning la hop ly vi hai run do do hai thuoc tinh khac nhau.

Phan can dieu chinh la cach dien dat "nerf". Muc tieu phai la xay dung baseline
manh va minh bach nhat, giu lai DenseNet scratch lam control, khong phai tim mot
cach lam DenseNet giam diem. Pilot DenseNet truoc la quyet dinh hop ly; viec co
doi protocol cho cac CNN con lai hay khong chi nen quyet dinh sau khi thay ket
qua va chi phi cua pilot nay.

## 7. Vi sao chon contrastive learning

Contrastive learning khong nen duoc bien minh chi bang "noi tieng". Ly do dung
hon la day la mot lua chon pilot thuc dung, phu hop voi cau hoi benchmark:

- khong can nhan trong giai doan pretraining, nen co the dung train volumes ma
  khong lam thay doi nhan downstream;
- hoc embedding truc tiep, phu hop voi ca linear probe va full fine-tuning;
- khong can them decoder reconstruction lon nhu masked autoencoding/autoencoder;
- da co nhieu recipe on dinh cho CNN nhu SimCLR, MoCo, BYOL va VICReg;
- de tach tac dong cua initialization/pretraining khoi tac dong cua DenseNet
  ma khong phai xay lai mot pipeline 3D qua phuc tap.

Contrastive learning khong dac biet danh rieng cho CNN. No dung duoc cho ca CNN
va ViT. CNN chi co loi the thuc dung la inductive bias khong gian va local
structure, thuong phu hop voi MRI khi du lieu co han; con objective contrastive
la thanh phan hoc representation, khong phai ly do kien truc bat buoc.

### 7.1. So voi cac lua chon khac

| Lua chon | Ly do khong phai pilot dau tien |
|---|---|
| Masked autoencoding/reconstruction | Tu nhien hon voi ViT, nhung CNN can them decoder/masking pipeline; chi phi va confound lon hon, reconstruction cung khong dam bao representation discriminative cho KL |
| Autoencoder 3D | Co the hoc anatomy, nhung de hoc chi tiet pixel/low-level va khong phai decision boundary downstream |
| DINO/BYOL/VICReg | Van la lua chon hop le; can teacher/EMA hoac covariance/variance tuning, nen phuc tap hon cho pilot dau tien |
| Rotation/jigsaw/pretext task | Gia dinh ve hinh hoc co the khong phu hop voi MRI sagittal va co the tao shortcut |
| ImageNet supervised pretraining | Khac mien voi MRI va khong kiem tra duoc loi the in-domain unlabeled pretraining |
| Contrastive learning | Encoder-only, linear-probe friendly, co recipe CNN ro rang va de so sanh scratch voi SSL |

### 7.2. Contrastive khong tu dong la re

Vanilla SimCLR can hai view va negative samples trong batch. Voi physical B8,
so negative rat nho, nen ket qua co the nhay va khong phai luc nao cung re hon
MAE. Neu dung contrastive co negative, pilot can ghi ro temperature, so view,
augmentation va co dung memory queue hay khong. MoCo-style queue co the giup
giam phu thuoc batch nhung them state va hyperparameter. BYOL/VICReg tranh negative
queue nhung can kiem tra collapse va tuning rieng.

Vi vay, "re" nen hieu la re ve implementation va de audit trong pilot, khong
phai chac chan re ve GPU time. Truoc khi chay full pretraining, can do smoke
ngan de do peak VRAM, step time va tinh on dinh.

### 7.3. Dieu kien de contrastive hop ly cho MRI

- Chi pretrain tren split `train`; khong dung `val/test` de chon epoch.
- Augmentation phai giu anatomy va khong pha huy tin hieu KL; random crop, flip,
  intensity va rotation phai duoc kiem tra thay vi copy nguyen recipe anh tu
  nhien.
- Neu co hai scan/side cua cung patient, can ghi ro cach tao negative va tranh
  coi cung patient la hai instance hoan toan doc lap neu sampler biet patient ID.
- Giai doan downstream van phai dung validation-only checkpoint rule va report
  day du metric/artifact nhu cac run khac.

Ket luan: contrastive la lua chon pilot hop ly vi label-free, embedding-oriented,
CNN-compatible va de audit; khong phai vi no la phuong phap SSL duy nhat hay
chac chan tot nhat cho MRI. Neu muon claim phuong phap SSL tot nhat, can them
ablation voi it nhat mot nhom khac nhu reconstruction hoac BYOL/VICReg. Neu muc
tieu chi la tao baseline DenseNet manh va minh bach, contrastive mot recipe co
queue/no-negative la du de bat dau, mien la khong goi no la pretraining parity
hoan hao voi 3DINO.

## 8. Batch size 8 tren server 20GB

Physical batch `8` co the du cho contrastive pretraining neu objective duoc
thiet ke de khong phu thuoc hoan toan vao in-batch negatives. No khong phai la
lua chon ly tuong cho vanilla SimCLR voi hai view dong thoi:

- `B=8` volume tao ra `2B=16` views;
- moi anchor chi co khoang `14` negatives trong cung step;
- neu hai side cua cung patient cung xuat hien, so negative doc lap thuc te con
  it hon;
- hai view lam activation memory tang dang ke. DenseNet B8 hien da co peak
  khoang 14.8GB BF16, nen khong duoc gia dinh rang hai-view B8 se van fit 20GB.

### Khuyen nghi thuc dung

Uu tien mot recipe co memory queue, vi du MoCo-style:

- giu physical query batch `8` neu smoke test xac nhan du VRAM;
- dung queue detached de bo sung negative, thay vi goi queue la effective
  gradient batch;
- ghi ro queue size, momentum encoder, temperature va augmentation;
- neu them momentum encoder lam vuot VRAM, giam batch pretraining hoac chuyen
  key encoder sang cach tinh khong luu activation, nhung phai ghi day la
  pretraining-specific resource ablation.

Queue feature ton rat it VRAM so voi activation, nhung queue khong lam objective
MoCo tro thanh SimCLR voi batch that lon. Khong duoc dung gradient accumulation
roi goi la effective contrastive batch lon neu loss denominator khong nhin thay
cac mau cua cac micro-batch.

Neu khong muon dung queue, co the pilot BYOL/SimSiam/VICReg, nhung phai theo doi
collapse va tinh on dinh covariance/variance. Barlow Twins dac biet khong phu
hop lam lua chon dau tien voi batch 8 vi covariance batch rat thua.

Truoc full pretraining can co admission smoke rieng: hai view, mot optimizer
step, peak allocated/reserved VRAM, loss finite, embedding variance/cosine va
BN behavior cua DenseNet. Downstream van co the giu physical batch `8`; neu giai
doan SSL phai dung batch khac, can ghi ro do la protocol rieng cua pretraining,
khong silently thay doi batch cua benchmark.

## 9. Contrastive chi la mot ho trong SSL

SSL la ten goi bao quat, khong phai tat ca method SSL deu la contrastive:

| Method | Ho SSL | Negative explicit? | Ghi chu voi batch 8 |
|---|---|---:|---|
| SimCLR | Pairwise contrastive | Co | Can nhieu in-batch negatives; khong ly tuong voi B8 |
| MoCo | Contrastive + momentum queue | Co | Phu hop hon voi B8 vi queue tach khoi activation batch |
| BYOL | Self-distillation, negative-free | Khong | Co the tranh queue; can theo doi collapse |
| SimSiam | Self-distillation, negative-free | Khong | Don gian hon BYOL; stop-gradient la thanh phan quan trong |
| VICReg | Invariance + variance/covariance regularization | Khong | Khong can negatives nhung batch nho lam covariance kem on dinh |
| Barlow Twins | Redundancy reduction | Khong | Batch 8 khong phai lua chon dau tien vi cross-correlation uoc luong yeu |
| DINO | Teacher-student self-distillation | Khong theo nghia co dien | Teacher/EMA, centering/sharpening; gan voi ViT nhieu hon |
| MAE/autoencoder | Reconstruction/masked modeling | Khong | Them decoder va activation; tu nhien hon voi ViT hon DenseNet |
| Rotation/jigsaw | Pretext transformation prediction | Khong | De tao shortcut va co the khong phu hop hinh hoc MRI |
| DeepCluster/SwAV | Clustering/prototype assignment | Khong theo cap pairwise | Hoc assignment/prototype; can them co che cluster |

Vi vay BYOL, SimSiam, VICReg, Barlow Twins va DINO khong nen goi chung la
contrastive learning. Chung co the dung hai view, nhung hai view khong dong
nghia voi loss contrastive: diem phan biet la loss co day cac negative ra xa hay
khong.

Voi server 20GB, cac lua chon thuc dung la:

1. MoCo queue neu muon mot baseline contrastive ro rang voi physical B8.
2. SimSiam/BYOL neu muon tranh queue va chap nhan kiem tra collapse.
3. MAE neu cau hoi la hoc anatomy/pixel representation, nhung day la pipeline
   moi va khong con la pilot re.

Khong can chay tat ca cac ho SSL de hop thuc hoa baseline. Chi can chon mot
recipe co ly do, ghi ro no thuoc ho nao, va khong goi no la dai dien cho toan bo
SSL. Neu paper khong nghien cuu SSL, contrastive/MoCo hoac negative-free SSL
chi nen duoc xem la cach tao baseline pretrained, khong phai contribution moi.

## 10. Do pho bien cua SSL cho CNN

Can tach hai y nghia cua "pho bien":

1. Pho bien trong computer vision noi chung: DINO/DINOv2, MAE, SimCLR, MoCo,
   BYOL va SimSiam deu duoc nhac den nhieu, nhung DINO/MAE gan day nghieng
   nhieu ve ViT.
2. Pho bien va thuc dung voi CNN: cac baseline kinh dien nhat la SimCLR, MoCo,
   BYOL va SimSiam, thuong duoc danh gia bang ResNet/CNN.

Khong co mot phuong phap duy nhat duoc xem la chuan cho DenseNet 3D MRI. Trong
medical imaging 3D, contrastive learning va reconstruction/masked modeling deu
pho bien, nhung ket qua phu thuoc manh vao augmentation va mien du lieu.

| Method | Pho bien voi CNN | Hop voi B8/20GB | Nhan xet |
|---|---|---|---|
| SimCLR | Rat cao, kinh dien | Thap neu chi dung in-batch negatives | Can batch lon; khong phai lua chon thuc dung nhat o day |
| MoCo/MoCo v2 | Rat cao, kinh dien | Cao | Memory queue sinh ra de giam phu thuoc batch; lua chon de bien minh cho DenseNet B8 |
| BYOL | Cao | Trung binh-cao | Khong co negatives; can EMA teacher va theo doi collapse |
| SimSiam | Cao | Cao | Don gian, hop batch nho hon; can giu stop-gradient dung |
| VICReg/Barlow Twins | Trung binh | Thap-trung binh voi B8 | Regularization redundancy; covariance batch nho la rui ro |
| DINO/DINOv2 | Rat cao trong vision hien dai | Trung binh voi CNN | Chu yeu gan voi ViT/teacher-student token representation |
| MAE | Rat cao trong ViT/medical ViT | Thap-trung binh voi DenseNet | Can decoder/masking, khong phai baseline CNN re nhat |

Neu can mot lua chon vua pho bien vua phu hop voi rang buoc hien tai, MoCo-style
contrastive pretraining la ung vien manh nhat: reviewer nhan ra ngay, co tien le
voi CNN, va memory queue giai quyet phan nao van de batch 8. SimSiam la ung vien
thu hai neu muon pipeline don gian hon va khong muon duy tri queue.

Day la ly do thuc nghiem va engineering, khong phai ket luan rang MoCo la SSL
tot nhat cho MRI. Trong paper chi nen viet rang day la mot recipe SSL pho bien,
phu hop voi CNN va small-batch setting.
