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

## 11. Audit source DenseNet SSL - 2026-09-27

Da kiem tra package `code/baselines/densenet_MoCo/`. Day la code chay duoc cho
DenseNet-3D + MoCo, khong phai chi la ten dat trong doc.

### 11.1. Vi sao co the goi la MoCo v2-style

Trong `src/model.py` va `src/engine.py`, pipeline co day du cac thanh phan cot loi:

- `encoder_q`: DenseNet-3D bo classifier, global average pooling, feature_dim
  cua DenseNet121 la 1024;
- `encoder_k`: ban sao cua query encoder, khong nhan gradient, cap nhat tham so
  bang EMA;
- projector hai tang `Linear -> ReLU -> Linear`, sau do normalize embedding;
- positive logit la dot product cua query va key cung mot MRI;
- negative logits dung FIFO queue detached, voi temperature;
- keys duoc enqueue sau optimizer step;
- BatchNorm cua key branch van o train mode de cap nhat running statistics, trong
  khi tham so key chi duoc cap nhat bang EMA.

Vi vay, ten chinh xac nhat la **MoCo v2-style single-GPU implementation**.
Khong nen viet rang day la reproduction nguyen ban cua MoCo v2.

### 11.2. Nhung diem khac reproduction paper

Gia tri mac dinh hien tai la queue `4096`, physical batch `8`, temperature
`0.2`, momentum `0.999`, AdamW va 30 epoch khong co scheduler SSL. Data dung
TorchIO legacy cua baseline MRI, khong phai recipe anh tu nhien cua paper. Code
cung la single-GPU va khong co distributed shuffle-BN. Queue nho hon nhieu so
voi cac cau hinh MoCo kinh dien, nhung hop ly hon voi may 20GB.

Do do, neu chay, ten run nen ghi ro vi du:

```text
DenseNet121 + MoCo-v2-style, B8, K4096, AdamW, legacy_torchio, seed42
```

Khong duoc dung ket qua nay de noi rang da reproduce hyperparameter cua MoCo v2
paper. Day la mot baseline SSL pho bien duoc dieu chinh cho 3D MRI va small GPU.

### 11.3. Pham vi hien tai cua package

`stage=ssl` tao `final.pt`, `last.pt` va `encoder_q_only.pt`. Legacy
`stage=downstream` chi load `encoder_q_only.pt`, dong bang encoder va train
`Linear(1024,5)`; trong source `FrozenDenseNetHead`, BatchNorm cung duoc giu
eval. Nhanh legacy nay hien co:

- MoCo pretraining;
- frozen encoder + linear probe downstream.

Legacy stage nay khong co full supervised fine-tuning tu SSL initialization va
chi ghi loss/Accuracy. Khong dung no de tao ket qua final cho partial/full.

Da them nhanh `train_transfer.py` + `transfer.py` dung runner chung cho frozen,
partial va full transfer. Nhanh moi load `encoder_q_only.pt`, giu SSL checkpoint
co dinh va co checkpoint/metric/artifact theo protocol benchmark.

Legacy downstream chua tu tao day du AUC, QWK, confusion matrix, per-class
report va training curves. Nhanh transfer moi dung cac ham chung de tao cac
artifact nay; van phai chay trong moi truong server co day du PyTorch/sklearn/
matplotlib va kiem tra output truoc khi xem la ket qua final.

### 11.4. Ket luan ve code DenseNet

Code cua ban toi da chon dung huong MoCo v2 ve mat co che. Diem can phan biet
la:

1. **Dung ve ho phuong phap:** EMA key encoder + queue + InfoNCE + MLP projector.
2. **Chua phai paper-exact:** queue, optimizer, batch, epoch, augmentation va
   single-GPU policy la cau hinh rieng cho project.
3. **Da co duong benchmark chung cho transfer:** frozen probe legacy van giu
   nguyen, con frozen/partial/full moi dung common runner va bo metric/artifact
   chung; can phan biet ro hai duong chay nay trong manifest.

### 11.5. Khoang cach reproducibility va protocol

`CHECKPOINT_DESIGN.md` mo ta scheduler, scaler va RNG state trong checkpoint.
Sau audit, CLI da co `--resume`, luu `last.pt` sau moi epoch va khoi phuc
query/key/projector, queue, optimizer va Python/NumPy/Torch/CUDA/DataLoader
generator RNG state. Worker-level augmentation state van khong duoc dam bao
bit-exact sau restart; scheduler SSL hien tai khong ton tai vi SSL loop chua
dung scheduler.

Nhanh downstream cung khong phai ban sao nguyen ven cua downstream protocol
chung: code dung AdamW voi weight decay mac dinh `1e-4`, cross-entropy, khong co
OneCycleLR va khong giu best-validation-QWK song song. Batch/eval batch,
workers, seed va BF16 chi la cac phan dang khop. Khong duoc dung ket qua cua
package nay de noi rang DenseNet SSL da duoc chay duoi cung protocol voi cac
baseline migration hien tai neu chua sua hoac ghi ro cac khac biet nay.

Bo test hien tai co test data, model contract, preflight va memory; cac file
checkpoint roundtrip/BatchNorm rieng duoc liet ke trong design doc nhung chua
co day du trong thu muc tests. Can xem day la khoang trong implementation,
khong phai la test da pass.

## 12. R1 trong source code hien tai

`R1` la ten cua mot revision cua pipeline **I-JEPA 3D cho MRI**, khong phai ten
cua MoCo va khong phai mot loai DenseNet. Source chinh nam trong
`docs/3d_mri_pretraining_zoo/`; ban downstream duoc tach ra trong
`code/baselines/ijepa/`.

### 12.1. Co che hoc cua R1

R1 van la I-JEPA teacher-student, khong phai contrastive learning:

- encoder online nhin cac context patch;
- target encoder la ban sao EMA, nhin volume day du;
- predictor nhan context representation va mask token de du doan target patch
  representation;
- loss hien tai la Smooth L1 giua predictor output va target embedding;
- target encoder khong nhan gradient, chi cap nhat bang EMA sau optimizer step;
- `var_reg_weight=0.0`, nen VICReg-style variance regularization chi la tuy chon
  chong collapse, khong dang bat trong R1 checkpoint hien tai.

R1 khong dung negative queue. Vi vay khong duoc xep `R1` vao nhom MoCo hay
contrastive SSL.

### 12.2. Cac thay doi duoc goi la R1

Theo config `mri_vit_base_R1.yaml` va cac comment trong source, R1 gom cac diem
chinh sau:

- normalization theo foreground z-score, nguong percentile 20, clip [-5,5],
  thay cho min-max cua R0;
- RandomResizedCrop3D voi scale `0.5-1.0`, co co che tranh crop qua it
  foreground;
- random flip mot truc voi `flip_axis=-3` trong volume `(C,D,H,W)`; day la truc
  depth cua input SAG theo quy uoc hien tai;
- bo qua cac augmentation TorchIO cu nhu blur/noise/gamma/bias/motion trong
  pipeline pretraining R1; affine cung dang tat trong config;
- `fix_enc_clamp=true`, cho phep canh encoder mask dat toi da grid size thay vi
  bi day xuong `grid-1` nhu R0;
- predictor lay `grid_size` truc tiep tu encoder, khong hardcode `(10,10,10)`;
- batch/config toi uu lai cho MRI nho: 300 epoch, lr peak `1.5e-4`, warmup 20,
  EMA `0.999 -> 1.0`, crop day du `120x160x160` va patch `12x16x16` tao 1000
  token.

### 12.3. Cach doc ten checkpoint va ten run

`mri_vit_base_R1_flip-3_ep300.pth.tar` co the doc la: ViT-B 3D, R1 pipeline,
flip truc `-3`, checkpoint epoch 300. Downstream dung nhanh `target_encoder`
trong checkpoint, khong dung predictor va khong dung online encoder lam nhanh
chinh. Ban `.pth` da tach truoc day la byte-identical copy cua `.pth.tar`.

Trong migration, ten nhu `3DINO + DenseBus Weighted Sum R1` co nghia la
**3DINO downstream duoc chay voi input pipeline R1** (`ijepa_r1`); no khong co
nghia 3DINO backbone da duoc pretrain lai bang I-JEPA R1. Day la mot data/
preprocessing control, can tach biet voi `I-JEPA linear probe R1`.

### 12.4. Diem can kiem tra truoc khi dung R1 lam ket qua moi

- Xac nhan CSV, MRI root va path checkpoint tren server moi truoc khi chay;
- xac nhan checkpoint dung nested branch `target_encoder` va architecture patch
  `12x16x16`, 1000 token;
- log ro `flip_axis=-3`, foreground percentile 20, crop scale `0.5-1.0` va
  `ijepa_r1` trong run metadata;
- khong de source I-JEPA im lang thay file MRI thieu bang volume zero: ham
  `DESSDataset3D.__getitem__` trong source zoo hien tai dang co fallback nay.
  Preflight phai kiem tra het cac path CSV truoc run, va neu phat hien missing
  file thi dung run thay vi de zero volume di vao pretraining;
- khong gop ket qua R1 voi legacy TorchIO neu khong ghi ro pipeline, vi hai
  nhanh nay co normalization va augmentation khac nhau.

## 13. Quyet dinh moi: DenseNet R1 truoc khi thu SSL - 2026-09-27

Kết quả DenseNet121 train from scratch hiện tại được tạo bằng pipeline cũ
`legacy_torchio`, trong khi các nhánh còn lại trong queue mới dùng pipeline R1
của I-JEPA. Vì vậy, kết quả DenseNet scratch hiện tại chưa phải một control
công bằng theo input protocol mới.

### 13.1. Việc phải làm đầu tiên trên server

Trước khi pretrain DenseNet bằng MoCo, phải chạy lại DenseNet121 train from
scratch với `data_pipeline=ijepa_r1`, ít nhất ba seed `42/43/44`. Dùng output
root mới, không ghi đè artifact scratch legacy:

```bash
for SEED in 42 43 44; do
  bash code/baselines/densenet/scripts/train.sh \
    /network-volume/evk/output/densenet_r1_scratch_seed${SEED} \
    --data_pipeline ijepa_r1 --num_workers 8 --seed "$SEED" --amp
done
```

Trước khi chạy phải kiểm tra và thay lại `EVK_ROOT`, `EVK_PYTHON`, `EVK_CSV`
và `EVK_DATA_ROOT` theo server thực tế. Mỗi seed phải có `meta.json`,
`best_acc.pt`, `best_kappa.pt`, `test_evaluation/test_metrics.json`, AUC,
confusion matrix, per-class CSV, predictions và training curves. Đây là control
DenseNet R1; không được trộn mean của nó với mean của các seed legacy.

### 13.2. Thứ tự thí nghiệm sau control R1

1. DenseNet121 scratch + R1, seed `42/43/44`.
2. DenseNet121 MoCo v2-style pretraining chỉ trên split train.
3. Từ cùng checkpoint MoCo đã khai báo trước, chạy riêng:
   - frozen encoder + linear probe;
   - partial fine-tuning;
   - full supervised fine-tuning.

Linear probe, partial và full là ba downstream run khác nhau. Không chọn
checkpoint SSL bằng nhãn validation/test; SSL dùng epoch đã khai báo trước,
downstream chọn checkpoint bằng validation Accuracy theo protocol chung rồi test
một lần cho từng checkpoint cần báo cáo.

MoCo cũng đã có cờ `--data_pipeline`. Run SSL chính sau control R1 phải dùng
`--data_pipeline ijepa_r1`; mặc định code vẫn là `legacy_torchio` để bảo toàn
hành vi của các run MoCo cũ nếu có.

## 14. Batch size cho DenseNet MoCo trên GPU 20GB

Không nên kết luận `batch càng lớn càng tốt`. MoCo có hai view và hai encoder,
nhưng query branch mới giữ activation cho backward; key branch chạy trong
`no_grad`, nên VRAM không tăng đúng gấp đôi như một SimCLR hai-view có gradient
cho cả hai nhánh. Ngược lại, query/key vẫn làm peak memory cao hơn supervised
DenseNet, và hai encoder làm tăng memory của tham số.

Batch lớn hơn thường giúp BatchNorm và số key mới đưa vào queue mỗi optimizer
step tốt hơn, nhưng:

- làm tăng peak VRAM và thời gian mỗi step;
- thay đổi số optimizer step mỗi epoch và tốc độ queue refresh;
- có thể làm thay đổi dynamics khi giữ `K=4096`, temperature và learning rate;
- không thể được gọi là tương đương với gradient accumulation nếu loss vẫn chỉ
  nhìn queue ở thời điểm từng micro-batch.

Với dữ liệu train 5,698 volume và queue `K=4096`, B8 đã làm queue đầy sau
  khoảng 512 step, tức chưa tới một epoch. Vì vậy không cần ép B thật lớn chỉ
  để có đủ negative. Khuyến nghị admission test theo thứ tự B4, B8, rồi chỉ thử
  B12/B16 nếu còn margin VRAM:

```bash
for B in 4 8 12; do
  bash code/baselines/densenet_MoCo/scripts/train.sh \
    /network-volume/evk/output/moco_mem_smoke_b${B} \
    --epochs 1 --max_steps 2 --train_bs "$B" --num_workers 0 --amp \
    --data_pipeline ijepa_r1
done
```

Mỗi smoke phải ghi peak allocated/reserved VRAM, loss finite, queue pointer,
query/key shape và embedding statistics. Chọn batch lớn nhất vẫn có margin an
toàn (không sát trần 20GB), sau đó giữ cố định batch đó cho mọi seed MoCo. Không
được chọn B riêng theo seed hoặc sau khi nhìn downstream test.

Do supervised DenseNet B8 trước đây đã khoảng 14.8GB BF16, B8 là ứng viên đầu
tiên hợp lý nhưng **chưa được coi là đã đủ** cho MoCo cho tới khi smoke trên
đúng server pass. Nếu B8 vượt 20GB, giảm physical batch xuống B4 trước; giữ
queue `K=4096` và ghi rõ đây là pretraining-specific memory adjustment.

### 14.1. Cách đọc batch và queue

Trong run MoCo, `train_bs=B` là số volume vật lý, không phải số view. Mỗi batch
tạo `B` query và `B` key; queue chứa các key detached từ các batch trước. Queue
không nhận gradient và không làm encoder học với một batch gradient lớn hơn.

### 14.2. Các downstream transfer đã bổ sung

Đã thêm `code/baselines/densenet_MoCo/transfer.py`,
`code/baselines/densenet_MoCo/train_transfer.py` và
`code/baselines/densenet_MoCo/scripts/transfer.sh`. Ba chế độ dùng runner chung
để giữ metric, checkpoint, resume và artifact cũ:

```bash
# frozen encoder + linear probe
bash code/baselines/densenet_MoCo/scripts/transfer.sh OUT \
  --ssl_checkpoint SSL/encoder_q_only.pt --transfer_mode frozen

# partial: classifier + block cuối (mặc định 1 block)
bash code/baselines/densenet_MoCo/scripts/transfer.sh OUT \
  --ssl_checkpoint SSL/encoder_q_only.pt --transfer_mode partial \
  --unfreeze_last_n 1

# full supervised fine-tuning
bash code/baselines/densenet_MoCo/scripts/transfer.sh OUT \
  --ssl_checkpoint SSL/encoder_q_only.pt --transfer_mode full
```

## 15. Implementation audit and locked execution notes - 2026-09-27

### 15.1. Batch size decision

MoCo khong co quy tac `batch cang lon cang tot`. Query branch giu activation cho
backward; key branch chay trong `no_grad`, nhung van co them encoder/projector,
BatchNorm state va chi phi forward. Batch lon hon thay doi VRAM, BatchNorm, so
key duoc nap vao queue moi step va so optimizer step moi epoch. Queue khong lam
physical batch tro thanh mot batch gradient lon hon.

Admission bat buoc tren dung GPU 20GB:

1. Smoke B4, B8, sau do B12/B16 neu B8 con du margin.
2. Ghi `allocated` va `reserved` peak VRAM, loss finite, queue pointer, query/key
   shape va embedding statistics.
3. Chon mot B lon nhat con margin an toan va giu cung B cho moi seed MoCo.
4. Khong chon B theo seed hoac sau khi xem downstream test.

B8 la ung vien dau tien vi supervised DenseNet truoc day fit khoang 14.8GB
BF16, nhung chi duoc chap nhan sau smoke MoCo. Neu B8 OOM, dung B4 va giu
`K=4096`; khong goi day la gradient-accumulation equivalent.

### 15.2. Shared code contract for downstream

| Chuc nang | Duong chay benchmark | Ghi chu |
|---|---|---|
| Frozen/linear probe | `train_transfer.py --transfer_mode frozen` | Encoder va BatchNorm frozen; chi train head |
| Partial fine-tuning | `train_transfer.py --transfer_mode partial` | Head + block cuoi va `norm5` mac dinh; `--unfreeze_last_n` de doi |
| Full fine-tuning | `train_transfer.py --transfer_mode full` | Load encoder MoCo roi mo toan bo DenseNet + head |
| Metric/artifact | `common.runner` | Dung AUC, QWK, confusion matrix, per-class CSV, predictions va curves |
| Resume | `last.pt` cua common runner | Khoi phuc model, optimizer, scheduler, history va process/DataLoader RNG best effort |

`densenet_MoCo/train.py --stage downstream` van duoc giu nguyen cho tuong thich
legacy frozen-head. No khong phai duong chay chinh cho ket qua benchmark vi no
khong tao day du bo metric/artifact cua common runner. Khong tron artifact cua
legacy downstream voi artifact cua transfer runner.

Resume khong duoc goi la bit-exact: process RNG va DataLoader generator duoc
luu, nhung RNG noi bo cua worker va mot so backend GPU van co the khac sau restart.
Neu resume, giu nguyen output directory, command, data/model hashes, seed, batch,
pipeline va epoch horizon; khong dung resume de doi protocol giua chung.

### 15.3. R1 dependency and path preflight

`data_pipeline=ijepa_r1` duoc dung cho control DenseNet scratch va MoCo SSL
chinh sau control. R1 khong can TorchIO; code da lazy-import TorchIO chi cho
`legacy_torchio`. Preflight van phai kiem tra CSV, split, toan bo duong dan MRI,
Python environment va checkpoint truoc khi mo run.

Thu tu khoa hoc da khoa:

1. Chay DenseNet121 scratch voi `ijepa_r1`, seeds `42/43/44`, output root moi.
2. Chon batch MoCo bang smoke tren server 20GB.
3. Chay MoCo SSL chi tren train split voi `ijepa_r1` va epoch da khai bao truoc.
4. Tu cung SSL checkpoint da ghi hash, chay frozen, partial va full rieng biet.
5. Chon checkpoint downstream bang validation Accuracy, sau do test mot lan;
   khong chon SSL epoch bang test.

Lenh control scratch phai duoc sua cac path theo server moi truoc khi chay:

```bash
for SEED in 42 43 44; do
  bash code/baselines/densenet/scripts/train.sh \
    /network-volume/evk/output/densenet_r1_scratch_seed${SEED} \
    --data_pipeline ijepa_r1 --num_workers 8 --seed "$SEED" --amp
done
```

Can check lai va thay `EVK_ROOT`, `EVK_PYTHON`, `EVK_TRAIN_CSV`/`EVK_CSV`,
`EVK_VAL_CSV`, `EVK_TEST_CSV`, `EVK_DATA_ROOT`, pretrained paths va output root
truoc khi chay. Neu path khong khop, dung lai de hoi/xac nhan; khong tu dong
tao du lieu thay the, khong de loader nuot file thieu.

Runner chung đã có `best_acc.pt`, `best_kappa.pt`, validation early stopping,
resume qua `last.pt`, AUC, QWK, confusion matrix, per-class CSV, predictions và
training curves. Code transfer mới không sửa hành vi của `densenet.train` hoặc
`densenet_MoCo.train --stage downstream` cũ. Với CSV tách riêng, transfer có
thể nhận thêm `--val_csv` và `--test_csv`; unified CSV vẫn là mặc định.

## 16. Current queued DenseNet MoCo transfer - 2026-09-28

The user requested one frozen-encoder linear-probe pilot after DenseNet R1
scratch seed 46 finishes. The queued run uses MoCo seed 42's
`encoder_q_only.pt`, validates its SHA256 lineage to `final.pt`, and trains
only `Linear(1024, 5)` with the shared R1 runner. Its output is
`output/migration_20gb_20260917/baselines/densenet_moco_r1_linear_probe_seed42`.

It keeps the R1 comparison protocol: seed 42, physical B8, eval B4, BF16, four
workers/four CPU threads, 30 epochs, patience 10 with the E25 minimum, validation
Accuracy selection, focal loss, Adam, and the scratch R1 OneCycle learning-rate
settings. A controller waits for seed46 completion, takes the common GPU lock,
checks the four-CPU/CUDA/BF16 environment and performs an actual R1 B8 forward
smoke before training. Partial/full fine-tuning and any later run are not
authorized in this queue; review this pilot first.
