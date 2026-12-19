# creates the photo filters used by RemiBooth
import cv2
import numpy as np
from functools import lru_cache


# saves the colour settings so they do not have to be calculated again for every pixel
@lru_cache(maxsize=32)
def make_colour_tables(brightness, contrast, fade, red, green, blue):
    # each colour can have a value between 0 and 255
    pixel_values = np.arange(256, dtype=np.float32)
    adjusted_values = (pixel_values - 128) * contrast + 128 + brightness

    colour_tables = []

    # OpenCV stores colours in blue, green, red order
    for colour_strength in (blue, green, red):
        new_values = adjusted_values * colour_strength

        # adds a faded effect and keeps the colour values between 0 and 255
        new_values = new_values * (1 - fade / 255) + fade
        colour_tables.append(np.clip(new_values, 0, 255).astype(np.uint8))

    return tuple(colour_tables)


# adjusts the colours, brightness, contrast and sharpness of a photo
def apply_filter(frame, brightness, contrast, saturation,
                 fade, red, green, blue, sharpness):

    # gets the saved colour settings and applies them to each colour separately
    blue_table, green_table, red_table = make_colour_tables(
        brightness, contrast, fade, red, green, blue
    )

    blue_channel, green_channel, red_channel = cv2.split(frame)

    # combines the adjusted blue, green and red colours into one image
    image = cv2.merge((
        cv2.LUT(blue_channel, blue_table),
        cv2.LUT(green_channel, green_table),
        cv2.LUT(red_channel, red_table)
    ))

    # blends the photo with a grey version to change how colourful it looks
    if saturation != 1:
        grey_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        grey_image = cv2.cvtColor(grey_image, cv2.COLOR_GRAY2BGR)
        image = cv2.addWeighted(image, saturation, grey_image, 1 - saturation, 0)

    # compares the photo with a blurred version to make details sharper
    if sharpness > 0:
        blurred_image = cv2.GaussianBlur(image, (0, 0), 2)
        image = cv2.addWeighted(image, 1 + sharpness, blurred_image, -sharpness, 0)

    return image


# adds random light and dark specks to create a grainy photo effect
def add_grain(frame, amount=6):
    if amount <= 0:
        return frame.copy()

    # uses the same random value for all three colours at each pixel
    noise = np.empty(frame.shape[:2], dtype=np.int16)
    cv2.randn(noise, 0, float(amount))
    grain = cv2.merge((noise, noise, noise))

    # adds the grain to the photo and keeps valid colour values
    grainy_image = cv2.add(frame.astype(np.int16), grain)
    return np.clip(grainy_image, 0, 255).astype(np.uint8)


# calculates and saves adjusted pixel values to make bright areas darker
@lru_cache(maxsize=16)
def make_highlight_table(amount):
    pixel_values = np.arange(256, dtype=np.float32) / 255.0
    return np.clip((pixel_values - amount * pixel_values ** 3) * 255, 0, 255).astype(np.uint8)


# reduces the brightness of highlights in the photo
def reduce_highlights(frame, amount=0.25):
    return cv2.LUT(frame, make_highlight_table(amount))


# makes darker areas of the photo look deeper
def deepen_blacks(frame, amount=0.18):
    image = frame.astype(np.float32) / 255.0

    # measures how bright each pixel is and calculates its new brightness
    brightness_values = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    darker_values = np.clip(
        brightness_values - amount * (1 - brightness_values) ** 2, 0, 1
    )
    brightness_ratio = darker_values / np.maximum(brightness_values, 0.00001)

    # applies the brightness change to all three colours
    image *= brightness_ratio[:, :, None]

    # converts the colour values back to their normal range of 0 to 255
    return np.clip(image * 255, 0, 255).astype(np.uint8)


# ========== PHOTO FILTERS ==========

# keeps the original photo without changing it
def original(frame):
    return frame.copy()


# creates a warm vintage effect with softer highlights and grain
def vintage(frame):
    filtered_image = apply_filter(frame, brightness=-5, contrast=1.22,
                                  saturation=0.90, fade=0, red=1.08,
                                  green=1.06, blue=0.90, sharpness=0.25)
    filtered_image = reduce_highlights(filtered_image, amount=0.25)
    return add_grain(filtered_image, amount=6)


# removes colour and increases contrast for a black and white photobooth effect
def black_and_white(frame):
    return apply_filter(frame, brightness=5, contrast=1.25,
                        saturation=0, fade=5, red=1.0,
                        green=1.0, blue=1.0, sharpness=0.30)


# creates a soft pink effect with darker blacks
def rose(frame):
    filtered_image = apply_filter(frame, brightness=0, contrast=1.05,
                                  saturation=0.92, fade=0.08, red=1.06,
                                  green=0.96, blue=1.02, sharpness=0.15)
    return deepen_blacks(filtered_image, amount=0.18)


# creates a digital camera effect with brighter colours and sharper details
def digicam(frame):
    return apply_filter(frame, brightness=10, contrast=1.25,
                        saturation=1.15, fade=0, red=1.05,
                        green=1.0, blue=0.98, sharpness=0.50)


# creates a low quality digital camera effect with pixelation and grain
def low_res(frame):
    # change these settings to adjust the effect
    resolution_scale = 0.6
    jpeg_quality = 35
    grain_amount = 8

    image = apply_filter(frame, brightness=6, contrast=1.10,
                         saturation=1.1, fade=0, red=1.02,
                         green=1.04, blue=0.98, sharpness=0)

    # saves the original photo size and then makes the image smaller
    height, width = image.shape[:2]
    image = cv2.resize(image, (max(1, int(width * resolution_scale)),
                               max(1, int(height * resolution_scale))),
                       interpolation=cv2.INTER_AREA)

    # compresses the small image to make it look lower quality
    success, compressed_image = cv2.imencode(
        '.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

    if success:
        image = cv2.imdecode(compressed_image, cv2.IMREAD_COLOR)

    # adds grain and returns the image to its original size while keeping the pixelated effect
    image = add_grain(image, amount=grain_amount)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)


# connects each filter name shown on the camera to its function
FILTERS = {
    'Original': original,
    'Vintage': vintage,
    'Classic B&W': black_and_white,
    'Rose': rose,
    'Digicam': digicam,
    'LowRes': low_res,
}
