from base64 import b64encode
from io import BytesIO
from pathlib import Path
from time import perf_counter
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError
from tensorflow import keras
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.vgg19 import preprocess_input as vgg_preprocess
from ultralytics import YOLO
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
YOLO1_PATH = MODEL_DIR / "yolo1_lumbar.pt"
YOLO2_PATH = MODEL_DIR / "yolo2_disc.pt"
HYBRID_PATH = MODEL_DIR / "VGG19_ResNet50_Hybrid_Final.keras"
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 16_000_000
LUMBAR_CONFIDENCE = 0.50
DISC_CONFIDENCE = 0.25
YES_THRESHOLD = 0.50
# Keep your existing verified mappings here, if you already added them.
DISC_LEVEL_MAP = {}
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 1024 * 1024
for path in (YOLO1_PATH, YOLO2_PATH, HYBRID_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path}")
lumbar_detector = YOLO(str(YOLO1_PATH))
disc_detector = YOLO(str(YOLO2_PATH))
hybrid_model = keras.models.load_model(
    str(HYBRID_PATH),
    custom_objects={
        "preprocess_input": vgg_preprocess,
        "vgg_preprocess": vgg_preprocess,
        "resnet_preprocess": resnet_preprocess,
    },
    compile=False,
)
INPUT_SHAPE = tuple(hybrid_model.input_shape[1:])
IMAGE_SIZE = INPUT_SHAPE[:2]
def build_gradcam_parts(model):
    vgg = model.get_layer("vgg19")
    resnet = model.get_layer("resnet50")
    vgg_target = vgg.get_layer("block4_conv4").output
    resnet_target = resnet.get_layer("conv3_block4_out").output
    vgg_prefix = keras.Model(vgg.input, vgg_target)
    resnet_prefix = keras.Model(resnet.input, resnet_target)
    vgg_tail = keras.Model(vgg_target, vgg.output)
    resnet_tail = keras.Model(resnet_target, resnet.output)
    image_input = keras.Input(shape=INPUT_SHAPE)
    image = model.get_layer("strong_on_the_fly_augmentation")(
        image_input, training=False
    )
    vgg_map = vgg_prefix(
        model.get_layer("vgg19_preprocessing")(image), training=False
    )
    resnet_map = resnet_prefix(
        model.get_layer("resnet50_preprocessing")(image), training=False
    )
    feature_extractor = keras.Model(image_input, [vgg_map, resnet_map])
    vgg_features = keras.Input(shape=tuple(vgg_map.shape[1:]))
    resnet_features = keras.Input(shape=tuple(resnet_map.shape[1:]))
    vgg_vector = model.get_layer("vgg19_global_average_pooling")(
        vgg_tail(vgg_features, training=False)
    )
    resnet_vector = model.get_layer("resnet50_global_average_pooling")(
        resnet_tail(resnet_features, training=False)
    )
    x = model.get_layer("hybrid_feature_fusion")([vgg_vector, resnet_vector])
    x = model.get_layer("dense_512")(x)
    x = model.get_layer("batch_norm_1")(x, training=False)
    x = model.get_layer("dropout_1")(x, training=False)
    x = model.get_layer("dense_256")(x)
    x = model.get_layer("batch_norm_2")(x, training=False)
    x = model.get_layer("dropout_2")(x, training=False)
    binary_output = model.get_layer("binary_output")
    logit_layer = keras.layers.Dense(
        1,
        use_bias=binary_output.use_bias,
        trainable=False,
        name="gradcam_logit",
    )
    logit = logit_layer(x)
    logit_layer.set_weights(binary_output.get_weights())
    logit_head = keras.Model([vgg_features, resnet_features], logit)
    return feature_extractor, logit_head
gradcam_features, gradcam_head = build_gradcam_parts(hybrid_model)
def prepare_disc(crop):
    pixels = tf.convert_to_tensor(np.asarray(crop), dtype=tf.float32)
    return tf.image.resize(pixels, IMAGE_SIZE, method="bilinear")
def make_gradcam_map(features, gradients):
    if gradients is None:
        raise RuntimeError("Grad-CAM gradient is disconnected.")
    tf.debugging.assert_all_finite(gradients, "Invalid Grad-CAM gradients.")
    weights = tf.reduce_mean(gradients[0], axis=(0, 1))
    heatmap = tf.nn.relu(tf.reduce_sum(features[0] * weights, axis=-1))
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap))
    return tf.image.resize(
        heatmap[..., None], IMAGE_SIZE, method="bilinear"
    )[..., 0]
def model_input_preview(resized_crop):
    pixels = np.clip(np.rint(resized_crop.numpy()), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)




def gradcam_scores(resized_crop):
    batch = resized_crop[None, ...]
    # Run both prefixes outside the tape.
    vgg_features, resnet_features = gradcam_features(batch, training=False)
    with tf.GradientTape(watch_accessed_variables=False) as tape:
        tape.watch([vgg_features, resnet_features])
        logit = gradcam_head(
            [vgg_features, resnet_features], training=False
        )[0, 0]
        target = tf.where(
            tf.sigmoid(logit) >= YES_THRESHOLD, logit, -logit
        )
    vgg_grads, resnet_grads = tape.gradient(
        target, [vgg_features, resnet_features]
    )
    vgg_map = make_gradcam_map(vgg_features, vgg_grads)
    resnet_map = make_gradcam_map(resnet_features, resnet_grads)
    return ((vgg_map + resnet_map) / 2.0).numpy()




def generate_gradcam(crop):
    resized_crop = prepare_disc(crop)
    combined = gradcam_scores(resized_crop)
    peak = tf.reduce_max(combined)
    if float(peak.numpy()) <= 0:
        return None, None
    display_map = tf.math.divide_no_nan(combined, peak).numpy()
    rgb_heatmap = colormaps["jet"](display_map, bytes=True)[..., :3]
    return Image.fromarray(rgb_heatmap), model_input_preview(resized_crop)
def decode_upload():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        raise ValueError("Please select an image first.")
    data = upload.stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Please upload an image up to 20 MB.")
    try:
        with Image.open(BytesIO(data)) as decoded:
            if decoded.format not in {"JPEG", "PNG"}:
                raise ValueError("Please upload a JPEG or PNG image.")
            if decoded.width * decoded.height > MAX_PIXELS:
                raise ValueError("Image dimensions are too large.")
            return ImageOps.exif_transpose(decoded).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("This image could not be opened.") from None
def image_src(image, image_format="PNG"):
    buffer = BytesIO()
    options = {"quality": 88} if image_format == "JPEG" else {}
    image.save(buffer, format=image_format, **options)
    mime = "jpeg" if image_format == "JPEG" else "png"
    return f"data:image/{mime};base64,{b64encode(buffer.getvalue()).decode('ascii')}"
def usable_box(xyxy, image):
    left, top, right, bottom = xyxy
    box = (
        int(np.clip(np.floor(left), 0, image.width)),
        int(np.clip(np.floor(top), 0, image.height)),
        int(np.clip(np.ceil(right), 0, image.width)),
        int(np.clip(np.ceil(bottom), 0, image.height)),
    )
    return box if box[2] > box[0] and box[3] > box[1] else None
@app.get("/")
def home():
    return render_template("index.html")
@app.errorhandler(413)
def upload_too_large(_):
    return jsonify(error="Please upload an image up to 20 MB."), 413
@app.post("/predict")
def predict():
    try:
        full_mri = decode_upload()
    except ValueError as error:
        return jsonify(error=str(error)), 400
    started = perf_counter()
    try:
        lumbar_result = lumbar_detector.predict(
            source=full_mri, conf=LUMBAR_CONFIDENCE, verbose=False
        )[0]
        lumbar_box = None
        if lumbar_result.boxes is not None and len(lumbar_result.boxes):
            boxes = lumbar_result.boxes.xyxy.cpu().numpy()
            scores = lumbar_result.boxes.conf.cpu().numpy()
            for index in np.argsort(scores)[::-1]:
                lumbar_box = usable_box(boxes[index], full_mri)
                if lumbar_box is not None:
                    break
        if lumbar_box is None:
            return jsonify(
                error="No lumbar region detected. Please upload a supported lumbar MRI."
            ), 422
        lumbar_crop = full_mri.crop(lumbar_box)
        disc_result = disc_detector.predict(
            source=lumbar_crop, conf=DISC_CONFIDENCE,
            iou=0.45, agnostic_nms=True, verbose=False
        )[0]
        if disc_result.boxes is None or not len(disc_result.boxes):
            return jsonify(
                error="Lumbar region detected, but no discs were detected."
            ), 422
        boxes = disc_result.boxes.xyxy.cpu().numpy()
        class_ids = disc_result.boxes.cls.cpu().numpy().astype(int)
        confidences = disc_result.boxes.conf.cpu().numpy()
        best_by_level = {}
        for index in np.argsort(-confidences, kind="stable"):
            local_box = usable_box(boxes[index], lumbar_crop)
            if local_box is None:
                continue
            raw_label = str(disc_result.names[class_ids[index]])
            level = DISC_LEVEL_MAP.get(raw_label, raw_label)
            if level not in best_by_level:
                best_by_level[level] = (level, local_box, lumbar_crop.crop(local_box))
        detected = sorted(best_by_level.values(), key=lambda disc: disc[1][1])
        if not detected:
            return jsonify(error="No usable disc boxes were detected."), 422
        batch = tf.stack([prepare_disc(crop) for _, _, crop in detected])
        scores = hybrid_model(batch, training=False).numpy().ravel()
        annotated = full_mri.copy()
        draw = ImageDraw.Draw(annotated)
        offset_x, offset_y = lumbar_box[:2]
        discs = []
        for (level, box, crop), score in zip(detected, scores):
            yes_score = float(score)
            is_positive = yes_score >= YES_THRESHOLD
            left, top, right, bottom = box
            full_box = (
                left + offset_x,
                top + offset_y,
                right + offset_x - 1,
                bottom + offset_y - 1,
            )
            color = "#ff758c" if is_positive else "#54e1c4"
            draw.rectangle(full_box, outline=color, width=3)
            draw.text(
                (full_box[0], max(0, full_box[1] - 14)),
                f"{level} {'Yes' if is_positive else 'No'}",
                fill=color,
                stroke_width=1,
                stroke_fill="black",
            )
            discs.append({
                "level": level,
                "yes_score": yes_score,
                "is_positive": is_positive,
                "crop_src": image_src(crop),
            })
        print(
            f"Analysis finished in {perf_counter() - started:.2f}s "
            f"| {len(discs)} disc(s)",
            flush=True,
        )
        return jsonify(
            annotated_mri_src=image_src(annotated, "JPEG"),
            lumbar_crop_src=image_src(lumbar_crop, "JPEG"),
            flagged_levels=list(dict.fromkeys(
                disc["level"] for disc in discs if disc["is_positive"]
            )),
            discs=discs,
        )
    except Exception:
        app.logger.exception("MRI analysis failed")
        return jsonify(error="Analysis could not be completed. Check the terminal."), 500
@app.post("/gradcam")
def gradcam():
    try:
        crop = decode_upload()
        started = perf_counter()
        heatmap, preview = generate_gradcam(crop)
        print(f"Grad-CAM generated in {perf_counter() - started:.2f}s", flush=True)
        if heatmap is None:
            return jsonify(message="No positive Grad-CAM response for this crop.")
        return jsonify(gradcam_src=image_src(heatmap), model_input_src=image_src(preview))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except Exception:
        app.logger.exception("Grad-CAM failed")
        return jsonify(error="Grad-CAM could not be generated. Check the terminal."), 500
def to_logit(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)




def occlusion_scores(resized, patch_size=32):
    image = resized.numpy()
    height, width = image.shape[:2]
    patch = min(patch_size, height, width)
    stride = patch
    rows = sorted(set(range(0, height - patch + 1, stride)) | {height - patch})
    cols = sorted(set(range(0, width - patch + 1, stride)) | {width - patch})
    positions = [(y, x) for y in rows for x in cols]
    baseline = float(hybrid_model(image[None], training=False).numpy()[0, 0])
    baseline_logit = float(to_logit(baseline))
    fill = np.median(image, axis=(0, 1))
    drops = np.zeros((height, width), dtype=np.float64)
    coverage = np.zeros((height, width), dtype=np.int32)


    for start in range(0, len(positions), 8):
        chunk = positions[start:start + 8]
        masked = np.repeat(image[None], len(chunk), axis=0)
        for i, (y, x) in enumerate(chunk):
            masked[i, y:y + patch, x:x + patch] = fill


        scores = hybrid_model(masked, training=False).numpy().ravel()
        for (y, x), drop in zip(chunk, baseline_logit - to_logit(scores)):
            region = np.s_[y:y + patch, x:x + patch]
            drops[region] += drop
            coverage[region] += 1


    positive = np.maximum(drops / coverage, 0)
    return positive, baseline, baseline_logit




def generate_occlusion(crop):
    resized = prepare_disc(crop)
    positive, baseline, baseline_logit = occlusion_scores(resized, patch_size=56)
    peak = float(positive.max())
    normalized = positive / peak if peak > 0 else positive
    grayscale = Image.fromarray(np.rint(normalized * 255).astype(np.uint8))
    smoothed = grayscale.filter(ImageFilter.GaussianBlur(radius=16))
    display = np.asarray(smoothed, dtype=np.float32)
    display_peak = float(display.max())
    if display_peak > 0:
        display /= display_peak
    rgb = colormaps["jet"](display, bytes=True)[..., :3]
    return Image.fromarray(rgb), model_input_preview(resized), baseline, baseline_logit, peak




@app.post("/guided-gradcam")
def guided_gradcam():
    try:
        resized = prepare_disc(decode_upload())
        scores = gradcam_scores(resized)
        if float(scores.max()) <= 0:
            return jsonify(message="No positive Grad-CAM activation for this disc.")


        positive, _, _ = occlusion_scores(resized, patch_size=56)
        peak = float(positive.max())
        guided = np.where((positive > 0) & (positive == peak), scores, 0.0)
        use_guidance = float(guided.max()) > 0
        display = guided if use_guidance else scores
        rgb = colormaps["jet"](display / display.max(), bytes=True)[..., :3]
        return jsonify(
            gradcam_src=image_src(Image.fromarray(rgb)),
            guided=use_guidance,
            model_input_src=image_src(model_input_preview(resized)),
        )
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except Exception:
        app.logger.exception("Guided Grad-CAM failed")
        return jsonify(error="Grad-CAM could not be generated. Check the terminal."), 500


@app.post("/occlusion")
def occlusion():
    try:
        crop = decode_upload()
        heatmap, preview, score, logit, peak = generate_occlusion(crop)
        return jsonify(
            occlusion_src=image_src(heatmap),
            model_input_src=image_src(preview),
            original_yes_score=score,
            original_yes_logit=logit,
            largest_average_drop=peak,
        )
    except ValueError as error:
        return jsonify(error=str(error)), 400
    except Exception:
        app.logger.exception("Occlusion analysis failed")
        return jsonify(error="Occlusion could not be generated. Check the terminal."), 500




if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)



