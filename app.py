import os
from flask import Flask, render_template, request
from predict import predict_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
PRED_FOLDER = "static/predictions"

# إنشاء المجلدات إذا لم تكن موجودة تلقائياً
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PRED_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # التحقق من وجود الملف في الطلب لتفادي الأخطاء المفاجئة
    if "image" not in request.files:
        return "لم يتم رفع أي صورة", 400
        
    file = request.files["image"]
    
    if file.filename == "":
        return "اسم الملف فارغ", 400

    # تحديد مسارات الحفظ الفعلية على السيرفر
    upload_path = os.path.join(UPLOAD_FOLDER, file.filename)
    prediction_path = os.path.join(PRED_FOLDER, file.filename)

    # حفظ الصورة الأصلية
    file.save(upload_path)

    # تشغيل نموذج الـ U-Net لإنتاج الـ Mask
    predict_image(upload_path, prediction_path)

    # نمرر المسارات النسبية (بدون كلمة static) لكي يقرأها الـ HTML عبر url_for بشكل سليم
    return render_template(
        "index.html",
        original=f"uploads/{file.filename}",
        prediction=f"predictions/{file.filename}"
    )

# --- هذا هو الجزء السحري الناقص الذي يضمن بقاء السيرفر حياً ويعمل ---
if __name__ == "__main__":
    # تشغيل السيرفر على بورت 5000 ووضع الـ debug لتحديث الكود تلقائياً عند التعديل
    app.run(debug=True, port=5000)