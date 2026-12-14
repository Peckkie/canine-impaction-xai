# DINOv3 ViT-B/16 linear probe

| | |
|---|---|
| น้ำหนักตั้งต้น | DINOv3 (self-supervised, LVD-1689M) |
| ส่วนที่เทรน | ไม่เทรน backbone ใช้ logistic regression บน feature |
| รหัสการทดลอง | E2.1a, E2.1b |
| วิธีอธิบายผลที่ใช้คู่กัน | ไม่ใช้ |

## ไฟล์

- `model.py` สร้างโมเดลและกำหนดค่าที่ต่างจากโมเดลอื่น (ชื่อ weight, learning rate, ส่วนที่เทรน)
- `train.py` คำสั่งเทรนตามวิธี hold-out (train 80% แบ่ง 5 fold, test 20%)

## วิธีรัน

```bash
python models/dinov3_probe/train.py --exp E2.1b --task b
```

ผลลัพธ์เขียนลง `runs_holdout/` จากนั้นสรุปด้วย `python src/summarize_holdout.py`
