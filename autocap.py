import concurrent.futures
import requests
import os
import re
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from io import BytesIO

print("Loading BLIP model...")
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-large", use_fast=True)
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large")
print("Model loaded successfully!")


class ImageCaptioner:
    def __init__(self, processor, model):
        self.processor = processor
        self.model = model

    def generate_caption_from_bytes(self, image_bytes):
        """Generate caption directly from image bytes"""
        try:
            image = Image.open(BytesIO(image_bytes)).convert('RGB')
            inputs = self.processor(images=image, return_tensors="pt")
            outputs = self.model.generate(
                **inputs,
                max_length=10,
                min_length=3,
                num_beams=3,
                do_sample=True,
                temperature=0.7
            )
            caption = self.processor.decode(
                outputs[0], skip_special_tokens=True)
            return caption
        except Exception as e:
            print(f"Error generating caption: {str(e)}")
            return "unnamed_image"

    def sanitize_filename(self, caption, max_length=50):
        """Convert caption to a safe filename"""
        caption = re.sub(r'[<>:"/\\|?*]', '', caption)
        caption = caption.replace(' ', '_')
        caption = re.sub(r'_+', '_', caption)
        caption = caption.strip('_')

        if len(caption) > max_length:
            caption = caption[:max_length]

        return caption if caption else "unnamed_image"


def download_and_process(url, index, captioner, folder_path="files"):
    try:
        response = requests.get(url, timeout=30)
        os.makedirs(folder_path, exist_ok=True)

        # Generate caption from downloaded bytes
        caption = captioner.generate_caption_from_bytes(response.content)
        safe_filename = captioner.sanitize_filename(caption)
        file_path = os.path.join(folder_path, f"{safe_filename}.jpg")

        # Handle filename conflicts
        counter = 1
        while os.path.exists(file_path):
            file_path = os.path.join(
                folder_path, f"{safe_filename}_{counter}.jpg")
            counter += 1

        # Save file
        with open(file_path, "wb") as f:
            f.write(response.content)

        print(f"✓ {os.path.basename(file_path)}: {caption}")
        return {"path": file_path, "caption": caption}

    except Exception as e:
        print(f"✗ Error with image {index}: {str(e)}")
        return None


def main():
    url = "https://picsum.photos/2000/3000"
    num_images = 10
    captioner = ImageCaptioner(processor, model)

    print(f"Processing {num_images} images...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(download_and_process, url, i, captioner)
                   for i in range(num_images)]

        results = [future.result()
                   for future in concurrent.futures.as_completed(futures)]

    successful = [r for r in results if r is not None]
    print(
        f"\nDone! Successfully processed {len(successful)}/{num_images} images")


if __name__ == "__main__":
    main()
