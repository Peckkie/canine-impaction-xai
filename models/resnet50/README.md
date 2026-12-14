# ResNet-50

| | |
|---|---|
| น้ำหนักตั้งต้น | ImageNet-1k (supervised) |
| ส่วนที่เทรน | ทั้งโมเดล |
| รหัสการทดลอง | E2.2a, E2.2b |
| วิธีอธิบายผลที่ใช้คู่กัน | Grad-CAM, HiResCAM |

## ไฟล์

- `model.py` สร้างโมเดลและกำหนดค่าที่ต่างจากโมเดลอื่น (ชื่อ weight, learning rate, ส่วนที่เทรน)
- `train.py` คำสั่งเทรนตามวิธี hold-out (train 80% แบ่ง 5 fold, test 20%)

## วิธีรัน

```bash
python models/resnet50/train.py --exp E2.2b --task b
```

ผลลัพธ์เขียนลง `runs_holdout/` จากนั้นสรุปด้วย `python src/summarize_holdout.py`
