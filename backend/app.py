from flask import Flask, request, jsonify, send_file
import requests as r
import base64
from PIL import Image, ImageOps
from io import BytesIO
from flask_cors import CORS
import cv2
import numpy as np
from diffusers.utils import load_image, make_image_grid


app = Flask(__name__)
CORS(app)

ENDPOINT_URL = ""
HF_TOKEN = ""

# convert base64 string to an image
def decode_base64_image(base64_str):
    image_data = base64_str.split(",")[1] if "base64," in base64_str else base64_str
    image_bytes = base64.b64decode(image_data)
    image = Image.open(BytesIO(image_bytes))
    return image

def preprocess_image_for_canny(image, is_drawn_image, target_size=(1024, 1024)):
    image = image.resize(target_size)

    if is_drawn_image:
        # Invert the grayscale image for the drawn image
        grayscale_image = np.array(image.convert("L"))
        inverted_image = ImageOps.invert(Image.fromarray(grayscale_image))
        grayscale_image = np.array(inverted_image)
        canny_image = Image.fromarray(grayscale_image)
    else:
        # Canny edge detection
        grayscale_image = np.array(image)
        edges = cv2.Canny(grayscale_image, 100, 200)
        image = edges[:, :, None]
        image = np.concatenate([image, image, image], axis=2)
        canny_image = Image.fromarray(image)
    return canny_image


# encode image to base64
def encode_image_image(image):
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

# the request to Hugging Face API
def predict(prompt, image_base64, negative_prompt=None, without_controlnet=False):
    if "k_kanishka_m" in prompt:
        prompt += ", male, high definition, cinematic lighting, high resolution"
    else:
        prompt += ", high definition, cinematic lighting, high resolution"

    request_payload = {
        "inputs": prompt,
        # "image": image_base64,  # Base64 encoded image string
        # "negative_prompt": negative_prompt
    }

    if not without_controlnet:
        request_payload["image"] = image_base64

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
        "Accept": "image/png",  # important to get an image back
    }
    print(request_payload)

    response = r.post(ENDPOINT_URL, headers=headers, json=request_payload)
    if response.status_code != 200:
        raise Exception("Prediction failed: " + response.text)

    # Convert response to image
    img = Image.open(BytesIO(response.content))
    return img


@app.route("/generate-image", methods=["POST"])
def generate_image():
    data = request.json
    prompt = data.get("prompt", "")
    image_base64 = data.get("image", "")
    negative_prompt = data.get("negative_prompt", "")
    is_drawn_image = data.get(
        "is_drawn_image", False
    )
    without_controlnet = data.get("withoutControlnet", False)

    try:
        if not image_base64:
            image = Image.new("RGB", (1024, 1024), color="black")
        else:
            image = decode_base64_image(image_base64)
            image.save("bfore.png")

        # Preprocess the image
        preprocessed_image = preprocess_image_for_canny(image, is_drawn_image)
        preprocessed_image.save("received_image.png")
        image_base64 = encode_image_image(preprocessed_image)
        img = predict(prompt, image_base64, negative_prompt, without_controlnet)

        # Send the generated image back to the frontend
        img_io = BytesIO()
        img.save(img_io, "PNG")
        img_io.seek(0)
        return send_file(img_io, mimetype="image/png")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
