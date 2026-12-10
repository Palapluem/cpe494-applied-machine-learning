# Assignment 7 · Naïve Bayes

อัปเดต 10 ธันวาคม 2026 · โฟลเดอร์รายวิชาเรียก Assignment 7 ส่วนปก PDF ใช้ชื่อ Assignment 8

งานนี้ใช้ categorical Naïve Bayes ตามใบงาน: อ่าน IR 8 ค่าและ smell 1 ค่า, แปลงเป็น bin, คำนวณ prior/CPT ด้วย lecture m-estimate `m=1`, แล้วเลือก MAP จาก 4 actions โดยตรงทุก tick ไม่มี memory หรือ recovery override ใน controller

## โค้ดสำหรับให้ TA รีวิว

สำเนาสาธารณะของ source, simulator, tests และข้อมูลฝึกที่จำเป็นอยู่ใน [implementation snapshot](implementation/README.md) คัดจาก cpe-aml branch `assignment-7-nb` commit `6129e9a`; repo cpe-aml ยังคงเป็น private.

## ชุดข้อมูล

`data/history_all.csv` มี **15,640 แถว** จาก A4 **14,652** แถวและ manual A7 **988** แถว; action counts F/B/L/R = **9,323/1,250/2,426/2,641**. SHA-256: `0302ccca047280e021d445fdfc2f9e3d37d60eed543fd1bdeb0e442605b11d9a`.

ใช้ sensor ครบทั้ง 9 ช่องและ action pairs ตามใบงาน. Smell bin ตรงกลางมีความกว้าง **20° (−10° ถึง +10°)** ตามภาพโจทย์; แก้ encoder และเพิ่ม boundary checks แล้ว.

## ผลตรวจล่าสุด

ทดสอบแบบจับคู่ 20 ฉากใหม่ × 5,000 actions (รวม **100,000 actions**) บน simulator ต้นฉบับ: history ปัจจุบันได้ **1 food / 9,895 collisions**. พบ pose cycle 20/20 ฉาก และ stationary tail อย่างน้อยครึ่งรอบ 12/20 ฉาก.

ตรวจ sensitivity เพิ่มด้วย A7 environment (Python 3.11 / Kivy 2.3.2) และ smell bin ±10°: `m=1, 2, 3, 5` ให้ผลเหมือนกันที่ 1 food / 0 collisions ใน 12 ฉาก × 3,000 actions; พบวงวน 12/12 ฉาก. A4-only history ก็ให้ผลเหมือน A4+A7 ในชุดฉากนี้. ปรับ prior exponent เป็น 0.5 แล้วอาหารเพิ่ม 2→8 แต่ชนเพิ่ม 4,926→9,900 และวงวนแย่ลง จึงไม่เลือกใช้.

ข้อมูลครู sensor-guided จาก A7 ทำได้ 77 foods / 0 collisions ใน 12,000 actions แต่ครูมี temporal memory ซึ่ง controller NB ไม่มี. เมื่อนำเฉพาะ state ที่มี action label สอดคล้องกันมาฝึก ผล pilot ยังไม่ผ่าน: เลือกหนึ่งแถวต่อ state แล้วผลอาหาร/ชนไม่เปลี่ยน; ใช้ทุกแถวที่สอดคล้องกันได้ 5 foods แต่ชนเพิ่มจาก 2,953 เป็น 8,355 ในชุดพัฒนา 8 ฉาก. การแปลง output จาก A5 ANN เป็น actions ของ A7 ก็ไม่ช่วยและถูกตัดออก.

จึงคง `history_all.csv` เดิมไว้. หลักฐานยังไม่รองรับการอ้างว่าได้ 40 foods หรือเทียบเท่าคลิปตัวอย่าง; ใบงานไม่ได้กำหนดจำนวนอาหารขั้นต่ำเป็นตัวเลข และคลิปไม่มี seeds หรือ training histories สำหรับเทียบแบบจับคู่.

รายละเอียดการทดลองและข้อจำกัดอยู่ใน [README ของ source snapshot](implementation/README.md) และ [บันทึกแผน](PLAN.md).

## Verification

- `.venv/bin/python -m unittest discover -s tests -v` — **81 tests passed**.
- `.venv/bin/python -m compileall -q assignmentNB.py collect_history.py combine_histories.py evaluate_live.py evaluate_offline.py motion_metrics.py naive_bayes.py pysimbotlib tests`.
- Headless paired evaluation ran on macOS / Python 3.11 / Kivy 2.3.2. Windows GUI has not been verified.
