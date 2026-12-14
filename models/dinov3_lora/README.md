# DINOv3 ViT-B/16 + LoRA

| | |
|---|---|
| น้ำหนักตั้งต้น | DINOv3 (self-supervised, LVD-1689M) |
| ส่วนที่เทรน | LoRA rank 8 ใน attention และหัวจำแนก (ราว 0.3% ของโมเดล) |
| รหัสการทดลอง | E2.4a, E2.4b |
| วิธีอธิบายผลที่ใช้คู่กัน | Grad-CAM บน patch token |

## ไฟล์

- `model.py` สร้างโมเดลและกำหนดค่าที่ต่างจากโมเดลอื่น (ชื่อ weight, learning rate, ส่วนที่เทรน)
- `train.py` คำสั่งเทรนตามวิธี hold-out (train 80% แบ่ง 5 fold, test 20%)

## วิธีรัน

```bash
python models/dinov3_lora/train.py --exp E2.4b --task b
```

ผลลัพธ์เขียนลง `runs_holdout/` จากนั้นสรุปด้วย `python src/summarize_holdout.py`
