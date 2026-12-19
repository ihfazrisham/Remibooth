
import cv2
import pygame
import pygame.gfxdraw
import math
import json
import socket
import ipaddress
import secrets
import threading
import time
import html
import mimetypes
import os
import shutil
import subprocess
import select
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import namedtuple

from pathlib import Path
from datetime import datetime
from filters import FILTERS
import numpy as np
from picamera2 import Picamera2
from evdev import InputDevice, ecodes

# sets up the display and makes the live preview run smoothly
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pygame.init()

# sets the width and height of the physical screen in pixels
SCREEN_WIDTH = 320
SCREEN_HEIGHT = 240
SCALE = 1
window = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
SCREEN_DEVICE_PATH = "/dev/fb0"
TOUCH_DEVICE_PATH = "/dev/input/event2"
PREVIEW_SIZE = (320, 180)
# sets how quickly the camera and display update
PREVIEW_FPS = 20
DISPLAY_FPS = 12
SHOW_SPEED_LOG = os.environ.get("REMIBOOTH_FPS_LOG", "0") == "1"
speed_log_start = time.monotonic()
preview_count = 0
screen = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Remibooth")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Segoe UI", 18)
small_font = pygame.font.SysFont("Segoe UI", 11)
countdown_font = pygame.font.SysFont(
    "Segoe UI", 75, bold=True
)


BACKGROUND_COLOUR = (55, 55, 55)
WHITE = (255, 255, 255)
# sets the grid opacity from 0 (invisible) to 255 (solid)
GRID_OPACITY = 130
GRID_THICKNESS = 1
ARROW_SIZE = 10
ARROW_THICKNESS = 2
SHUTTER_RADIUS = 20
COUNTDOWN_SECONDS = 3
FLASH_TIME_MS = 120

# uses a low resolution preview, but takes high quality photos without using too much memory
PHOTO_SIZE = (1536, 864)
camera = Picamera2()
preview_settings = camera.create_video_configuration(
    main={"size": PREVIEW_SIZE, "format": "RGB888"},
    buffer_count=3,
    controls={"FrameRate": PREVIEW_FPS},
)
photo_settings = camera.create_still_configuration(
    main={"size": PHOTO_SIZE, "format": "RGB888"},
    buffer_count=1,
)
camera.configure(preview_settings)
camera.start()
time.sleep(0.7)
# opens the physical screen so images can be written straight to it
screen_file = open(SCREEN_DEVICE_PATH, "r+b", buffering=0)
# checks the screen format and how many bytes each row uses
screen_info_folder = Path("/sys/class/graphics/fb0")
screen_file_width, screen_file_height = map(int, (screen_info_folder / "virtual_size").read_text().strip().split(","))
screen_bits_per_pixel = int((screen_info_folder / "bits_per_pixel").read_text())
row_size_file = screen_info_folder / "stride"
screen_row_bytes = int(row_size_file.read_text()) if row_size_file.exists() else screen_file_width * 2
if (screen_file_width, screen_file_height, screen_bits_per_pixel) != (SCREEN_WIDTH, SCREEN_HEIGHT, 16) or screen_row_bytes < SCREEN_WIDTH * 2:
    raise RuntimeError(f"Unexpected framebuffer: {screen_file_width}x{screen_file_height} {screen_bits_per_pixel}bpp stride={screen_row_bytes}")

# calibrates the touchscreen so touches are registered correctly
# finds the touchscreen by name so it still works after restarting
def find_touchscreen():
    from evdev import list_devices
    for path in list_devices():
        device = InputDevice(path)
        if "ADS7846" in device.name or "XPT2046" in device.name:
            os.set_blocking(device.fd, False)
            return device
        device.close()
    print("Touchscreen not detected; running with physical shutter only.", flush=True)
    return None

touchscreen = find_touchscreen()
raw_touch_x = 0
raw_touch_y = 0
finger_down = False
last_touch_time = 0.0
# keeps recent touch positions so inaccurate readings can be ignored
touch_points = []
got_touch_x = False
got_touch_y = False

# converts touchscreen readings into x and y positions on the display
# uses the measured touchscreen calibration for this physical display
def calibrate_touch(raw_touch_x, raw_touch_y):
    x = round((raw_touch_y - 200) * (SCREEN_WIDTH - 1) / 3500)
    y = round((3600 - raw_touch_x) * (SCREEN_HEIGHT - 1) / 3400)
    return max(0, min(SCREEN_WIDTH - 1, x)), max(0, min(SCREEN_HEIGHT - 1, y))

# reads finger presses and sends a click when the finger is released
def check_touchscreen():
    global raw_touch_x, raw_touch_y, finger_down, last_touch_time
    global touch_points, got_touch_x, got_touch_y
    if touchscreen is None:
        return
    # checks the touchscreen for new events without stopping the camera
    while select.select([touchscreen.fd], [], [], 0)[0]:
        try:
            events = touchscreen.read()
        except BlockingIOError:
            break
        for event in events:
            if event.type == ecodes.EV_ABS:
                if event.code == ecodes.ABS_X:
                    raw_touch_x = event.value
                    got_touch_x = True
                elif event.code == ecodes.ABS_Y:
                    raw_touch_y = event.value
                    got_touch_y = True
            elif event.type == ecodes.EV_SYN and event.code == ecodes.SYN_REPORT:
                # only records a point when both x and y readings have arrived
                if finger_down and got_touch_x and got_touch_y:
                    if 100 <= raw_touch_x <= 4000 and 100 <= raw_touch_y <= 4000:
                        touch_points.append((raw_touch_x, raw_touch_y))
                        if len(touch_points) > 12:
                            touch_points.pop(0)
                got_touch_x = False
                got_touch_y = False
            elif event.type == ecodes.EV_KEY and event.code == ecodes.BTN_TOUCH:
                if event.value == 1 and not finger_down:
                    finger_down = True
                    touch_points = []
                    got_touch_x = False
                    got_touch_y = False
                elif event.value == 0 and finger_down:
                    finger_down = False
                    # ignores quick repeated taps and uses the middle of the recent touch readings
                    current_time = time.monotonic()
                    if current_time - last_touch_time < 0.17:
                        continue
                    recent_points = touch_points[-7:]
                    if len(recent_points) >= 4:
                        recent_points = recent_points[1:]
                    if recent_points:
                        x_points, y_points = zip(*recent_points)
                        middle_x = int(np.median(x_points))
                        middle_y = int(np.median(y_points))
                        position = calibrate_touch(middle_x, middle_y)
                        pygame.event.post(pygame.event.Event(
                            pygame.MOUSEBUTTONDOWN, {"pos": position, "button": 1}
                        ))
                        last_touch_time = current_time

# checks whether a touch is inside a button, including a bit of extra space
def touch_inside_button(button_area, x, y, extra_width=5, extra_height=7):
    return button_area.inflate(extra_width * 2, extra_height * 2).collidepoint(x, y)

# reads the battery percentage from the UPS-Lite battery monitor
battery_connection = None
battery_percent = None
battery_voltage = None
last_battery_check = 0.0
last_battery_error = None

# only enable GPIO4 if no other accessory uses it and it changes from LOW to HIGH when USB power is connected
CHECK_CHARGER_GPIO4 = os.environ.get("REMIBOOTH_UPS_CHARGE_GPIO4", "0") == "1"
charger_connected = None
last_charger_check = 0.0
charger_pin_ready = False
last_charger_error = None

# checks whether external USB power is connected using GPIO4
def check_charger():
    global charger_connected, last_charger_check
    global charger_pin_ready, last_charger_error
    if not CHECK_CHARGER_GPIO4:
        return
    current_time = time.monotonic()
    # checks the charger status every three seconds
    if last_charger_check and current_time - last_charger_check < 3:
        return
    last_charger_check = current_time
    try:
        if not charger_pin_ready:
            subprocess.run(["pinctrl", "set", "4", "ip", "pn"],
                           check=True, timeout=2, capture_output=True, text=True)
            charger_pin_ready = True
        pin_result = subprocess.run(["pinctrl", "get", "4"],
                                check=True, timeout=2, capture_output=True, text=True)
        import re
        pin_level = re.search(r"\|\s*(hi|lo)\b", pin_result.stdout, re.I)
        if pin_level is None:
            raise ValueError(f"Unrecognised pinctrl result: {pin_result.stdout.strip()!r}")
        charger_connected = pin_level.group(1).lower() == 'hi'
        last_charger_error = None
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        charger_connected = None
        if str(error) != last_charger_error:
            print("UPS charger status unavailable:", error, flush=True)
            last_charger_error = str(error)

# wakes the battery monitor if needed and reads the percentage and voltage
def check_battery():
    global battery_connection, battery_percent, battery_voltage, last_battery_check
    global last_battery_error
    current_time = time.monotonic()
    if last_battery_check and current_time - last_battery_check < 15:
        return
    last_battery_check = current_time
    # uses I2C bus 1 and the CW2015 battery monitor at address 0x62
    try:
        import smbus
        if battery_connection is None:
            battery_connection = smbus.SMBus(1)
        # wakes the monitor if it is asleep and allows time for the reading to update
        battery_mode = battery_connection.read_byte_data(0x62, 0x0A)
        if (battery_mode & 0xC0) == 0xC0:
            battery_connection.write_byte_data(0x62, 0x0A, battery_mode & ~0xC0)
            print("CW2015 gauge woke from sleep; waiting for valid readings", flush=True)
            last_battery_check = current_time - 13.0
            battery_percent = None
            battery_voltage = None
            return
        # reads the two bytes that contain the battery percentage
        percent_bytes = battery_connection.read_i2c_block_data(0x62, 0x04, 2)
        percent = percent_bytes[0] + percent_bytes[1] / 256.0
        # converts the raw battery voltage to volts (0.305 mV per count)
        voltage_bytes = battery_connection.read_i2c_block_data(0x62, 0x02, 2)
        voltage = ((voltage_bytes[0] << 8) | voltage_bytes[1]) * 0.000305
        # accepts only realistic percentages and voltages; otherwise shows an unknown reading
        if 0 <= percent <= 100.99 and 2.5 <= voltage <= 4.5:
            battery_percent = max(0, min(100, round(percent)))
            battery_voltage = voltage
            last_battery_error = None
        else:
            raise ValueError(f"Invalid CW2015 reading: SOC={percent:.2f}%, V={voltage:.2f}")
    except (ImportError, OSError, ValueError) as read_error:
        battery_percent = None
        battery_voltage = None
        error = str(read_error)
        if error != last_battery_error:
            print("Battery gauge unavailable (check I2C 0x62):", error, flush=True)
            last_battery_error = error

# draws the battery icon, battery level and external power symbol
def draw_battery():
    # shows the battery percentage, or --% if the monitor is unavailable
    label = f"{battery_percent}%" if battery_percent is not None else "--%"
    battery_area = pygame.Rect(268, 7, 47, 19)
    pygame.draw.rect(screen, (25, 25, 25), battery_area, border_radius=4)
    pygame.draw.rect(screen, WHITE, (272, 12, 18, 10), width=1, border_radius=2)
    pygame.draw.rect(screen, WHITE, (290, 15, 2, 4))
    if battery_percent is not None:
        battery_bar_width = round(14 * battery_percent / 100)
        pygame.draw.rect(screen, (120, 213, 129) if battery_percent > 20 else (245, 180, 65),
                         (274, 14, battery_bar_width, 6))
    if charger_connected is True:
        # shows a lightning bolt when external power is connected; it does not measure charging current
        pygame.draw.rect(screen, (25, 25, 25), (277, 12, 11, 10))
        pygame.draw.polygon(screen, (255, 224, 90), [
            (283, 12), (279, 17), (282, 17),
            (280, 22), (287, 15), (284, 15), (286, 12)
        ])
    battery_text = small_font.render(label, True, WHITE)
    screen.blit(battery_text, (294, 11))

# ========== SD CARD STORAGE ==========
# checks the free space occasionally so the preview stays fast
free_storage_gb = None
last_storage_check = 0.0

# checks available SD card space in gigabytes every 30 seconds
def check_storage():
    global free_storage_gb, last_storage_check
    current_time = time.monotonic()
    if last_storage_check and current_time - last_storage_check < 30:
        return
    last_storage_check = current_time
    try:
        free_storage_gb = shutil.disk_usage(photo_folder).free / (1024 ** 3)
    except OSError:
        free_storage_gb = None

# draws the SD card icon and remaining space
def draw_storage():
    label = f"{free_storage_gb:.1f}G" if free_storage_gb is not None else "--G"
    storage_area = pygame.Rect(201, 7, 63, 19)
    pygame.draw.rect(screen, (25, 25, 25), storage_area, border_radius=4)
    # draws a small SD card icon
    pygame.draw.rect(screen, WHITE, (205, 11, 10, 12), width=1, border_radius=1)
    pygame.draw.line(screen, WHITE, (205, 15), (208, 11), 1)
    storage_text = small_font.render(label, True, WHITE)
    screen.blit(storage_text, storage_text.get_rect(midleft=(218, 16)))

# ========== CAMERA SETTINGS ==========

# stores the available filters and which one is currently selected
filter_names = list(FILTERS.keys())
filter_index = min(1, len(filter_names) - 1)

show_grid = True
mirror_photo = False

# stores the photo mode and the photos for the current session
photo_mode = "Photobooth"

session_photos = []
photos_needed = 4

countdown_started = None
flash_started = None
photo_saved_time = None

finished_strip = None
finished_strip_path = None

# ========== BUTTON POSITIONS ==========

preview_area = pygame.Rect(4, 4, 312, 176)

left_arrow = pygame.Rect(4, 60, 42, 65)
right_arrow = pygame.Rect(274, 60, 42, 65)

menu_button = pygame.Rect(9, 192, 39, 39)
# makes the invisible touch area larger so the menu is easier to press
menu_touch_area = pygame.Rect(4, 183, 75, 54)
menu_mode_button = pygame.Rect(32, 70, 118, 122)
menu_shutdown_button = pygame.Rect(170, 70, 118, 122)
menu_back_button = pygame.Rect(10, 198, 92, 37)

shutter_center = (160, 211)

# ========== REMIBOOTH LOGO ==========
LOGO_FILE = Path(__file__).resolve().parent / "RemiBooth.png"
logo_image = None

def load_logo():
    """loads the RemiBooth logo once so the preview stays fast"""
    global logo_image
    if logo_image is None and LOGO_FILE.exists():
        logo_image = cv2.imread(str(LOGO_FILE), cv2.IMREAD_UNCHANGED)
    return logo_image

def draw_logo_on_photo(photo_with_border, center_x, logo_top, target_width):
    """fits the logo onto the white area of a saved photo"""
    original_logo = load_logo()
    if original_logo is None:
        return 0
    # removes empty space around the logo
    if original_logo.ndim != 3:
        return 0
    opacity = original_logo[:, :, 3] if original_logo.shape[2] == 4 else np.full(original_logo.shape[:2], 255, np.uint8)
    visible_rows, visible_columns = np.where(opacity > 12)
    if not len(visible_columns):
        return 0
    cropped_logo = original_logo[visible_rows.min():visible_rows.max()+1, visible_columns.min():visible_columns.max()+1]
    logo_height, logo_width = cropped_logo.shape[:2]
    new_width = min(target_width, photo_with_border.shape[1] - 8)
    new_height = max(1, round(logo_height * new_width / logo_width))
    logo = cv2.resize(cropped_logo, (new_width, new_height), interpolation=cv2.INTER_AREA)
    left = int(center_x - new_width // 2)
    bottom = min(photo_with_border.shape[0], int(logo_top + new_height))
    if logo_top < 0 or bottom <= logo_top or left < 0 or left + new_width > photo_with_border.shape[1]:
        return 0
    logo_area = photo_with_border[logo_top:bottom, left:left+new_width]
    if logo.shape[2] == 4:
        logo_opacity = logo[:bottom-logo_top, :, 3:4].astype(np.float32) / 255
        # makes the logo black on the white area underneath the photo
        black_logo = np.full_like(logo_area, 28)
        logo_area[:] = np.clip(logo_area.astype(np.float32) * (1-logo_opacity) + black_logo*logo_opacity, 0, 255).astype(np.uint8)
    else:
        logo_area[:] = logo[:bottom-logo_top]
    return bottom-logo_top

def add_logo_to_photo(image):
    """adds a white area and logo beneath a single photo"""
    photo_height, photo_width = image.shape[:2]
    logo_width = max(70, round(photo_width * 0.16))
    # leaves a white area underneath the photo for the logo
    footer_height = max(70, round(photo_width * 0.105))
    photo_with_footer = np.full((photo_height + footer_height, photo_width, 3), 255, np.uint8)
    photo_with_footer[:photo_height] = image
    # fits the logo into the white area so it does not cover the photo
    logo = load_logo()
    if logo is not None:
        opacity = (logo[:, :, 3] if logo.ndim == 3 and logo.shape[2] == 4
                 else np.full(logo.shape[:2], 255, np.uint8))
        visible_rows, visible_columns = np.where(opacity > 12)
        if len(visible_columns):
            height_ratio = (visible_rows.max() - visible_rows.min() + 1) / (visible_columns.max() - visible_columns.min() + 1)
            logo_width = min(logo_width, int((footer_height - 16) / height_ratio))
    logo_height = max(1, round(logo_width * (height_ratio if logo is not None and len(visible_columns) else 1)))
    draw_logo_on_photo(photo_with_footer, photo_width // 2, photo_height + max(4, (footer_height - logo_height)//2), logo_width)
    return photo_with_footer

# ========== SAVED PHOTO FOLDER ==========

photo_folder = Path(__file__).resolve().parent / "captures"
photo_folder.mkdir(exist_ok=True)


# ========== DRAW TEXT ==========

# draws centred text with a small black shadow to make it easier to read
def draw_text(text, x, y, text_font=font):

    shadow = text_font.render(text, True, (0, 0, 0))
    label = text_font.render(text, True, WHITE)

    screen.blit(
        shadow,
        shadow.get_rect(center=(x + 1, y + 1))
    )

    screen.blit(
        label,
        label.get_rect(center=(x, y))
    )


# ========== DRAW GRID ==========

# draws two horizontal and two vertical lines over the preview
def draw_grid():

    overlay = pygame.Surface(
        preview_area.size,
        pygame.SRCALPHA
    )

    colour = (255, 255, 255, GRID_OPACITY)

    preview_width = preview_area.width
    preview_height = preview_area.height

    for line_number in (1, 2):

        x = preview_width * line_number // 3
        y = preview_height * line_number // 3

        pygame.draw.line(
            overlay, colour,
            (x, 0), (x, preview_height - 1),
            GRID_THICKNESS
        )

        pygame.draw.line(
            overlay, colour,
            (0, y), (preview_width - 1, y),
            GRID_THICKNESS
        )

    screen.blit(overlay, preview_area.topleft)


# ========== DRAW FILTER ARROWS ==========

# draws a left or right arrow to change the filter
def draw_arrow(x, y, direction):

    size = ARROW_SIZE

    if direction == "left":
        points = [
            (x + size, y - size),
            (x, y),
            (x + size, y + size)
        ]
    else:
        points = [
            (x - size, y - size),
            (x, y),
            (x - size, y + size)
        ]

    shadow = [
        (point_x + 1, point_y + 1)
        for point_x, point_y in points
    ]

    pygame.draw.lines(
        screen, (40, 40, 40), False,
        shadow, ARROW_THICKNESS + 1
    )

    pygame.draw.lines(
        screen, WHITE, False,
        points, ARROW_THICKNESS
    )



# draws the round white button used to take photos
def draw_shutter():

    x, y = shutter_center

    pygame.gfxdraw.filled_circle(
        screen, x, y,
        SHUTTER_RADIUS + 1,
        (20, 20, 20)
    )

    pygame.gfxdraw.aacircle(
        screen, x, y,
        SHUTTER_RADIUS + 1,
        (20, 20, 20)
    )

    pygame.gfxdraw.filled_circle(
        screen, x, y,
        SHUTTER_RADIUS, WHITE
    )

    pygame.gfxdraw.aacircle(
        screen, x, y,
        SHUTTER_RADIUS, WHITE
    )


# draws the gallery button on the camera screen
def draw_gallery_button():

    pygame.draw.rect(
        screen, WHITE,
        (278, 193, 18, 14),
        width=1,
        border_radius=2
    )

    pygame.draw.rect(
        screen, BACKGROUND_COLOUR,
        (274, 197, 18, 14),
        border_radius=2
    )

    pygame.draw.rect(
        screen, WHITE,
        (274, 197, 18, 14),
        width=1,
        border_radius=2
    )

    pygame.draw.lines(
        screen, WHITE, False,
        [(276, 208), (281, 202),
         (285, 206), (290, 201)],
        1
    )
    draw_text("Gallery", 285, 226, small_font)



def draw_menu_button():
    """draws the small menu button on the main screen"""
    pygame.draw.rect(screen, (38, 38, 38), menu_button, border_radius=8)
    pygame.draw.rect(screen, (110, 110, 110), menu_button, width=1, border_radius=8)
    center_x, center_y = menu_button.center
    for offset in (-5, 0, 5):
        pygame.draw.line(screen, WHITE, (center_x - 8, center_y + offset),
                         (center_x + 8, center_y + offset), 1)


def draw_photo_mode_icon(center_x, center_y):
    """draws one square for single mode or four squares for photobooth mode"""
    if photo_mode == "Photobooth":
        size, gap = 15, 6
        for row in range(2):
            for column in range(2):
                x = center_x - size - gap//2 + column * (size + gap)
                y = center_y - size - gap//2 + row * (size + gap)
                pygame.draw.rect(screen, WHITE, (x, y, size, size), border_radius=3)
    else:
        pygame.draw.rect(screen, WHITE, (center_x-19, center_y-17, 38, 34), width=3, border_radius=5)


# draws a power button for shutting down
def draw_power_icon(center_x, center_y):
    # draws the rounded power symbol
    pygame.draw.arc(screen, WHITE, (center_x-20, center_y-20, 40, 40),
                    math.radians(135), math.radians(405), 4)
    pygame.draw.line(screen, WHITE, (center_x, center_y-25), (center_x, center_y-1), 4)


# draws the menu with photo mode, shutdown and back buttons
def draw_menu():
    screen.fill((17, 18, 20))
    title = font.render("Menu", True, WHITE)
    screen.blit(title, title.get_rect(center=(160, 33)))
    for rect in (menu_mode_button, menu_shutdown_button):
        pygame.draw.rect(screen, (34, 35, 39), rect, border_radius=13)
        pygame.draw.rect(screen, (70, 72, 76), rect, 1, border_radius=13)
    draw_photo_mode_icon(menu_mode_button.centerx, 119)
    draw_power_icon(menu_shutdown_button.centerx, 119)
    label = "4 photos" if photo_mode == "Photobooth" else "1 photo"
    mode_label = small_font.render(label, True, (238, 238, 238))
    power_label = small_font.render("Shut down", True, (238, 238, 238))
    screen.blit(mode_label, mode_label.get_rect(center=(menu_mode_button.centerx, 165)))
    screen.blit(power_label, power_label.get_rect(center=(menu_shutdown_button.centerx, 165)))
    pygame.draw.rect(screen, (36, 37, 41), menu_back_button, border_radius=7)
    draw_text("Back", menu_back_button.centerx, menu_back_button.centery, small_font)


# ========== PHOTO PROGRESS ==========

# shows how many of the four photos have been taken
def draw_photo_progress():

    if photo_mode == "Photobooth":

        for photo_number in range(4):

            x = 248 + photo_number * 13

            if photo_number < len(session_photos):

                pygame.gfxdraw.filled_circle(
                    screen, x, 211, 3, WHITE
                )

            else:

                pygame.gfxdraw.aacircle(
                    screen, x, 211, 3, WHITE
                )


# resizes an image to fit inside an area without stretching it
def draw_image(image, image_area):


    image_height, image_width = image.shape[:2]

    scale = min(
        image_area.width / image_width,
        image_area.height / image_height
    )

    new_width = max(1, int(image_width * scale))
    new_height = max(1, int(image_height * scale))

    image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    display_image = pygame.image.frombuffer(
        image.tobytes(),
        (new_width, new_height),
        "RGB"
    )

    screen.blit(
        display_image,
        display_image.get_rect(center=image_area.center)
    )

# resets the previous session and starts the countdown for one or four photos
def start_session():

    global countdown_started
    global session_photos
    global photos_needed
    global finished_strip, finished_strip_path
    global photo_saved_time
    global flash_started

    session_photos = []
    flash_started = None

    finished_strip = None
    finished_strip_path = None
    photo_saved_time = None

    photos_needed = (
        4 if photo_mode == "Photobooth" else 1
    )

    countdown_started = pygame.time.get_ticks()




# adds the logo and saves a single photo with the current date and time
def save_photo(image):

    filename = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f.jpg"
    )

    path = photo_folder / filename

    saved_image = add_logo_to_photo(image)
    if not cv2.imwrite(
        str(path), saved_image,
        [cv2.IMWRITE_JPEG_QUALITY, 100]
    ):
        raise OSError("Could not save photograph")

    print("Photo saved:", path)
    return path



# ========== RESULTS SCREEN SETTINGS ==========

RESULT_BACKGROUND_COLOUR = (18, 18, 18)

PHOTO_WIDTH = 152
PHOTO_HEIGHT = 86

PHOTO_POSITIONS = [
    (5, 5),
    (163, 5),
    (5, 97),
    (163, 97)
]

back_button = pygame.Rect(236, 195, 76, 36)
result_share_button = pygame.Rect(99, 195, 65, 36)
result_delete_button = pygame.Rect(169, 195, 62, 36)


# ========== RESULTS SCREEN ==========

# shows the finished photo session with share, delete and back buttons
def draw_results():

    screen.fill(RESULT_BACKGROUND_COLOUR)

    # displays the four photos with white borders and room for buttons
    draw_session_photos(session_photos[:4], pygame.Rect(8, 5, 304, 178))

    draw_text("Strip saved!", 49, 213, small_font)
    draw_button("Share", result_share_button)
    draw_button("Delete", result_delete_button)
    draw_button("Back", back_button)


# ========== GALLERY SETTINGS AND SAVED SESSIONS ==========

PROJECT_FOLDER = Path(__file__).resolve().parent
SESSION_FOLDER = PROJECT_FOLDER / "gallery_sessions"
SESSION_FOLDER.mkdir(exist_ok=True)
STRIP_FOLDERS = [PROJECT_FOLDER / "strips", PROJECT_FOLDER / "photo_strips"]
STRIP_FOLDER = STRIP_FOLDERS[0]
STRIP_FOLDER.mkdir(exist_ok=True)
STRIP_JPEG_QUALITY = 95
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# shows one photo session per gallery page
gallery_open = False
gallery_page = 0
gallery_items = []
gallery_image_cache = {}
# stores the time, photo paths, item type, files to share, files to delete and session file
GalleryItem = namedtuple('GalleryItem', 'created photo_paths item_type share_files delete_files session_file')
gallery_share_button = pygame.Rect(185, 3, 60, 24)
gallery_delete_button = pygame.Rect(250, 3, 65, 24)

gallery_button = pygame.Rect(250, 190, 65, 45)
gallery_back = pygame.Rect(5, 3, 60, 24)
previous_button = pygame.Rect(5, 207, 50, 30)
next_button = pygame.Rect(265, 207, 50, 30)

GALLERY_WHITE = (255, 255, 255)
GALLERY_PHOTO_AREA = pygame.Rect(8, 30, 304, 175)
GALLERY_BORDER = 5
GALLERY_GAP = 4


# finds all supported image files in the given folders
def find_image_files(folders):
    return sorted({file_path for folder in folders if folder.exists()
                   for file_path in folder.rglob("*")
                   if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS})


def save_photo_strip(images):
    """saves four photos as one vertical strip and records each photo position"""
    if len(images) != 4:
        raise ValueError("A photobooth strip requires four photos")

    height, width = images[0].shape[:2]
    # makes the borders and gaps match the photo size
    border = max(6, round(width * 0.035))
    gap = max(4, round(width * 0.025))
    footer_height = max(95, round(width * 0.11))
    strip_image = np.full((2 * border + 4 * height + 3 * gap + footer_height,
                      width + 2 * border, 3), 255, dtype=np.uint8)
    photo_boxes = []
    for photo_number, photo in enumerate(images):
        if photo.shape[:2] != (height, width):
            photo = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)
        photo_top = border + photo_number * (height + gap)
        strip_image[photo_top:photo_top + height, border:border + width] = photo
        # records each photo position as x, y, width and height for the gallery
        photo_boxes.append([border, photo_top, width, height])

    # centres the RemiBooth logo underneath the four photos
    footer_top = photo_boxes[-1][1] + height
    logo = load_logo()
    logo_width = max(70, round(width * 0.18))
    if logo is not None:
        opacity = (logo[:, :, 3] if logo.ndim == 3 and logo.shape[2] == 4
                 else np.full(logo.shape[:2], 255, np.uint8))
        visible_rows, visible_columns = np.where(opacity > 12)
        if len(visible_columns):
            height_ratio = (visible_rows.max() - visible_rows.min() + 1) / (visible_columns.max() - visible_columns.min() + 1)
            logo_width = min(logo_width, int((footer_height - 16) / height_ratio))
    logo_height = max(1, round(logo_width * (height_ratio if logo is not None and len(visible_columns) else 1)))
    draw_logo_on_photo(strip_image, strip_image.shape[1] // 2,
                     footer_top + max(4, (footer_height - logo_height) // 2), logo_width)

    time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = STRIP_FOLDER / (time_stamp + "_strip.jpg")
    session_file = SESSION_FOLDER / (time_stamp + "_strip.json")
    temp_image_file = path.with_suffix(".tmp")
    temp_session_file = session_file.with_suffix(".tmp")
    success, jpeg_image = cv2.imencode(".jpg", strip_image,
                                  [cv2.IMWRITE_JPEG_QUALITY, STRIP_JPEG_QUALITY])
    if not success:
        raise OSError("Could not encode photobooth strip")
    session_data = {"created": datetime.now().timestamp(), "photos": [],
            "strips": [str(path.relative_to(PROJECT_FOLDER))], "boxes": photo_boxes}
    try:
        temp_image_file.write_bytes(jpeg_image.tobytes())
        temp_session_file.write_text(json.dumps(session_data), encoding="utf-8")
        # saves the photo positions before saving the strip so the gallery can find them
        temp_session_file.replace(session_file)
        temp_image_file.replace(path)
    except OSError:
        if not path.exists():
            session_file.unlink(missing_ok=True)
        raise
    finally:
        temp_image_file.unlink(missing_ok=True)
        temp_session_file.unlink(missing_ok=True)
    print("Strip saved:", path)
    return strip_image, path


# records which files belong to one photo session
def save_session_details(photo_paths, strips=()):
    # saves session information without changing the original images
    if not photo_paths:
        return
    session_data = {
        "created": datetime.now().timestamp(),
        "photos": [str(file_path.relative_to(PROJECT_FOLDER)) for file_path in photo_paths],
        "strips": [str(file_path.relative_to(PROJECT_FOLDER)) for file_path in strips],
    }
    session_file = SESSION_FOLDER / (photo_paths[0].stem + ".json")
    temp_file = session_file.with_suffix(".tmp")
    temp_file.write_text(json.dumps(session_data, indent=2), encoding="utf-8")
    temp_file.replace(session_file)


# gets the time from a photo filename or falls back to its file date
def get_photo_time(photo_path):
    try:
        return datetime.strptime(photo_path.stem, "%Y%m%d_%H%M%S_%f").timestamp()
    except ValueError:
        return photo_path.stat().st_mtime


# finds saved sessions and older photos, then sorts newest first
def load_gallery_items():
    items = []
    recorded_photos = set()
    recorded_strips = set()

    # reads the saved session records and checks that the images still exist
    for session_file in SESSION_FOLDER.glob("*.json"):
        try:
            session_data = json.loads(session_file.read_text(encoding="utf-8"))
            photo_paths = [PROJECT_FOLDER / file_path for file_path in session_data["photos"]]
            strips = [PROJECT_FOLDER / file_path for file_path in session_data.get("strips", [])]
            if not photo_paths and len(strips) == 1 and strips[0].is_file():
                photo_boxes = session_data.get("boxes")
                if (isinstance(photo_boxes, list) and len(photo_boxes) == 4 and
                        all(isinstance(photo_box, list) and len(photo_box) == 4 and
                            all(isinstance(box_value, int) for box_value in photo_box) for photo_box in photo_boxes)):
                    items.append(GalleryItem(float(session_data["created"]), strips, ("strip", photo_boxes), strips, strips, session_file))
                    recorded_strips.update(strips)
                    continue
            if len(photo_paths) not in (1, 4):
                continue
            if not all(file_path.is_file() for file_path in photo_paths):

                continue
            strips = [file_path for file_path in strips if file_path.is_file()]
            items.append(GalleryItem(float(session_data["created"]), photo_paths, "session",
                                        strips or photo_paths, photo_paths + strips, session_file))
            recorded_photos.update(photo_paths)
            recorded_strips.update(strips)
        except (OSError, ValueError, TypeError, KeyError):
            continue

    old_photos = sorted(
        (file_path for file_path in find_image_files([photo_folder]) if file_path not in recorded_photos),
        key=get_photo_time
    )
    old_strips = sorted(
        (file_path for file_path in find_image_files(STRIP_FOLDERS) if file_path not in recorded_strips),
        key=lambda file_path: file_path.stat().st_mtime
    )

    # tries to match older strips with photos taken around the same time
    for strip in old_strips:
        strip_time = strip.stat().st_mtime
        possible_photos = [file_path for file_path in old_photos if file_path not in recorded_photos
                      and 0 <= strip_time - get_photo_time(file_path) <= 35]
        matching_photos = possible_photos[-4:]
        photo_times = [get_photo_time(file_path) for file_path in matching_photos]
        if (len(matching_photos) == 4 and strip_time - photo_times[-1] <= 8
                and all(2 <= later_time - earlier_time <= 12 for earlier_time, later_time in zip(photo_times, photo_times[1:]))):
            items.append(GalleryItem(strip_time, matching_photos, "legacy_session", [strip], [strip], None))
            recorded_photos.update(matching_photos)
        else:
            # keeps old strips even if their original photos cannot be found
            items.append(GalleryItem(strip_time, [strip], "legacy_strip", [strip], [strip], None))

    # adds photos that could not be grouped as individual gallery items
    for path in old_photos:
        if path not in recorded_photos:
            items.append(GalleryItem(get_photo_time(path), [path], "single", [path], [path], None))

    return sorted(items, key=lambda item: item[0], reverse=True)


# loads the gallery and starts on the first page
def open_gallery():
    global gallery_open, gallery_page, gallery_items
    gallery_image_cache.clear()
    gallery_items = load_gallery_items()
    gallery_page = 0
    gallery_open = True


# loads a smaller photo and stores it temporarily for faster gallery browsing
def load_gallery_photo(path):
    # keeps no more than eight entries in the temporary gallery image cache
    cache_key = (path,)
    if cache_key not in gallery_image_cache:
        image = cv2.imread(str(path))
        if image is None:
            return None
        if len(gallery_image_cache) >= 8:
            gallery_image_cache.pop(next(iter(gallery_image_cache)))
        # shrinks the gallery images to save memory
        image_height, image_width = image.shape[:2]
        resize_ratio = min(1.0, 640 / max(image_height, image_width))
        if resize_ratio < 1:
            image = cv2.resize(image, (max(1, int(image_width * resize_ratio)),
                                      max(1, int(image_height * resize_ratio))),
                               interpolation=cv2.INTER_AREA)
        gallery_image_cache[cache_key] = image
    return gallery_image_cache[cache_key]


# gets the four separate photos from a strip using their saved positions
def load_photos_from_strip(path, photo_boxes):
    cache_key = (path, "strip_frames")
    if cache_key not in gallery_image_cache:
        image = cv2.imread(str(path))
        if image is None:
            return []
        strip_height, strip_width = image.shape[:2]
        photos = []
        for x, y, photo_width, photo_height in photo_boxes:
            # checks the saved photo box is actually inside the strip before cropping
            if min(x, y) < 0 or min(photo_width, photo_height) <= 0 or x + photo_width > strip_width or y + photo_height > strip_height:
                return []
            photo = image[y:y + photo_height, x:x + photo_width]
            resize_ratio = min(1.0, 640 / max(photo_height, photo_width))
            photos.append(cv2.resize(photo, (max(1, round(photo_width * resize_ratio)),
                                             max(1, round(photo_height * resize_ratio))),
                                     interpolation=cv2.INTER_AREA))
        if len(gallery_image_cache) >= 8:
            gallery_image_cache.pop(next(iter(gallery_image_cache)))
        gallery_image_cache[cache_key] = photos
    return gallery_image_cache[cache_key]


# tries to separate older strips that have no saved photo positions
def split_old_photo_strip(image):
    # finds four similar sized photos inside an old vertical strip
    import numpy as np
    if image is None:
        return []
    strip_height, strip_width = image.shape[:2]
    if strip_height < strip_width * 1.5:
        return []
    # looks for rows that are darker than the white borders to find the photos
    white_pixels = np.min(image, axis=2) >= 225
    center_pixels = white_pixels[:, int(strip_width * .12):max(int(strip_width * .88), 1)]
    photo_rows = (center_pixels.mean(axis=1) < .93)
    photo_ranges = []
    photo_start = None
    for y, has_photo in enumerate(photo_rows):
        if has_photo and photo_start is None:
            photo_start = y
        elif not has_photo and photo_start is not None:
            if y - photo_start >= strip_height * .09:
                photo_ranges.append((photo_start, y))
            photo_start = None
    if photo_start is not None and strip_height - photo_start >= strip_height * .09:
        photo_ranges.append((photo_start, strip_height))
    if len(photo_ranges) != 4:
        return []
    photo_heights = [last_row - first_row for first_row, last_row in photo_ranges]
    # rejects strips if the four photo areas are very different in size
    if max(photo_heights) > min(photo_heights) * 1.25:
        return []
    photo_pixels = np.concatenate([white_pixels[first_row:last_row] for first_row, last_row in photo_ranges], axis=0)
    photo_columns = np.flatnonzero(photo_pixels.mean(axis=0) < .95)
    if len(photo_columns) < strip_width * .5:
        return []
    left, right = int(photo_columns[0]), int(photo_columns[-1]) + 1
    if not all(1.05 < (right - left) / photo_height < 2.6 for photo_height in photo_heights):
        return []
    return [image[first_row:last_row, left:right] for first_row, last_row in photo_ranges]


# draws a single photo or four photos on a white background
def draw_session_photos(images, card_area):
    # adds white borders and gaps to make the photos look like prints
    pygame.draw.rect(screen, GALLERY_WHITE, card_area)
    inside_area = card_area.inflate(-2 * GALLERY_BORDER, -2 * GALLERY_BORDER)
    if len(images) == 4:
        photo_width = (inside_area.width - GALLERY_GAP) // 2
        photo_height = (inside_area.height - GALLERY_GAP) // 2
        for photo_number, image in enumerate(images):
            photo_area = pygame.Rect(inside_area.x + (photo_number % 2) * (photo_width + GALLERY_GAP),
                               inside_area.y + (photo_number // 2) * (photo_height + GALLERY_GAP), photo_width, photo_height)
            if image is not None:
                draw_image(image, photo_area)
    else:
        if images and images[0] is not None:
            draw_image(images[0], inside_area)


# shows the current gallery page and available navigation buttons
def draw_gallery():
    screen.fill((18, 18, 18))
    draw_text("Back", 34, 15, small_font)
    draw_text("Gallery", 120, 15)
    if not gallery_items:
        draw_text("No photos yet", 160, 120)
        return

    item = gallery_items[gallery_page]
    photo_paths, item_type = item.photo_paths, item.item_type
    draw_button("Share", gallery_share_button)
    draw_button("Delete", gallery_delete_button)
    if isinstance(item_type, tuple) and item_type[0] == "strip":
        images = load_photos_from_strip(photo_paths[0], item_type[1])
        if not images:
            images = [load_gallery_photo(photo_paths[0])]
    else:
        images = [load_gallery_photo(photo_path) for photo_path in photo_paths]
    if item_type == "legacy_strip":
        split_photos = split_old_photo_strip(images[0])
        if split_photos:
            images = split_photos
    draw_session_photos(images, GALLERY_PHOTO_AREA)
    if gallery_page > 0:
        draw_text("<", 30, 221)
    if gallery_page + 1 < len(gallery_items):
        draw_text(">", 290, 221)
    label = "Session" if len(images) == 4 else ("Old strip" if item_type == "legacy_strip" else "Photo")
    draw_text(f"{label} {gallery_page + 1}/{len(gallery_items)}", 160, 221, small_font)


# ========== UPDATE THE PHYSICAL SCREEN ==========

# sends the current screen image to the small Raspberry Pi display
def update_display():
    # only draws battery and storage information on the main camera screen
    if not gallery_open and finished_strip is None and popup is None:
        check_storage()
        draw_storage()
        draw_battery()
        draw_menu_button()
    # converts the image to the screen's 16-bit colour format and arranges the pixels correctly
    pixels = pygame.surfarray.pixels3d(screen)
    try:
        screen_pixels = cv2.cvtColor(pixels.transpose(1, 0, 2), cv2.COLOR_RGB2BGR565)
    finally:
        del pixels  # unlocks the screen image, even if the conversion fails
    # adds extra bytes to each row only if the hardware screen needs them
    if screen_row_bytes == SCREEN_WIDTH * 2:
        screen_bytes = screen_pixels.tobytes()
    else:
        extra_row_bytes = b"\x00" * (screen_row_bytes - SCREEN_WIDTH * 2)
        screen_bytes = b"".join(screen_pixels[y].tobytes() + extra_row_bytes for y in range(SCREEN_HEIGHT))
    screen_file.seek(0)
    screen_file.write(screen_bytes)
    pygame.display.flip()  # keeps the display and events updated
    clock.tick(DISPLAY_FPS)


# closes the gallery and clears its temporary images
def close_gallery():
    global gallery_open
    gallery_open = False
    gallery_image_cache.clear()


# moves to another gallery page without going past either end
def change_gallery_page(direction):
    global gallery_page
    gallery_page = max(0, min(len(gallery_items) - 1, gallery_page + direction))


# clears the finished session so the camera can take more photos
def close_results():
    global finished_strip, finished_strip_path, session_photos, countdown_started, flash_started, photo_saved_time
    finished_strip = None
    finished_strip_path = None
    session_photos = []
    countdown_started = None
    flash_started = None
    photo_saved_time = None


# ========== QR SHARING AND SAFE DELETION ==========

# uses port 8765 and lets each photo sharing link stay valid for ten minutes
SHARE_PORT = 8765
# sets the Pi's Wi-Fi IP address for photo sharing; use an empty string for automatic detection
SHARE_HOST = "10.42.0.1"
SHARE_TIME_SECONDS = 600
share_server = None
share_lock = threading.Lock()
active_share = None
# keeps the current share link and popup details
popup = None
popup_item = None
popup_from = None
popup_message = ""
qr_image = None
popup_back_button = pygame.Rect(8, 202, 90, 31)
popup_confirm_button = pygame.Rect(201, 202, 111, 31)


# draws a rounded button with a text label
def draw_button(label, button_area, colour=(55, 55, 55)):
    pygame.draw.rect(screen, colour, button_area, border_radius=5)
    draw_text(label, button_area.centerx, button_area.centery, small_font)


def check_photo_path(photo_path):
    """checks that a file is an image inside an allowed photo folder"""
    photo_path = Path(photo_path)
    full_path = photo_path.resolve()
    allowed_folders = [photo_folder, *STRIP_FOLDERS]
    # prevents sharing or deleting files outside the known photo folders
    if (photo_path.suffix.lower() not in IMAGE_EXTENSIONS or photo_path.is_symlink()
            or not any(full_path.is_relative_to(folder.resolve()) for folder in allowed_folders)):
        raise OSError("Invalid photo path")
    return full_path


# gets an IP address that a phone can use to reach the camera
def get_wifi_address():
    if SHARE_HOST:
        wifi_address = ipaddress.IPv4Address(SHARE_HOST)
        if wifi_address.is_loopback or wifi_address.is_unspecified:
            raise ValueError("Set SHARE_HOST to your Wi-Fi IPv4 address")
        return str(wifi_address)
    # finds the local Wi-Fi address without sending a network request
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as test_socket:
            test_socket.connect(("192.0.2.1", 80))
            address = test_socket.getsockname()[0]
            if not address.startswith("127.") and address != "0.0.0.0":
                return address
    except OSError:
        pass
    for network_info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        address = network_info[4][0]
        if not address.startswith("127.") and address != "0.0.0.0":
            return address
    raise OSError("Connect to Wi-Fi first")


class PhotoShareHandler(BaseHTTPRequestHandler):
    # disables normal web request logging to keep share links private
    def log_message(self, *args):
        # keeps private share links out of the console log
        pass

    # responds to a valid share link with a web page, photo, download or logo
    def do_GET(self):
        with share_lock:
            shared_photo = active_share
        # rejects expired links and requests that do not match the secret link
        if shared_photo is None or time.monotonic() >= shared_photo["expires"]:
            self.send_error(404, "Share link expired")
            return
        share_path = "/s/" + shared_photo["token"]
        if self.path not in (share_path, share_path + "/view", share_path + "/download", share_path + "/logo"):
            self.send_error(404)
            return
        filename = shared_photo["name"]
        if self.path == share_path + "/logo":
            try:
                response_bytes = LOGO_FILE.read_bytes()
            except OSError:
                self.send_error(404, "Logo unavailable")
                return
            content_type = "image/png"
        elif self.path == share_path:
            web_page = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Remibooth</title><style>
body{{margin:24px auto;padding:0 18px;max-width:520px;background:#151515;color:white;font:16px system-ui;text-align:center}}
img{{max-width:100%;max-height:66vh;object-fit:contain}}
.brand-logo{{display:block;width:118px;height:auto;max-height:100px;margin:4px auto 12px;filter:brightness(0) invert(1)}}
a{{display:block;background:white;color:#151515;padding:15px;border-radius:9px;text-decoration:none;font-weight:bold;margin:16px 0}}p{{color:#bbb}}</style>
<img class="brand-logo" src="{share_path}/logo" alt="Remibooth logo"><p>Your memories, saved.</p>
<img alt="Your photograph" src="{share_path}/view">
<a href="{share_path}/download" download="{html.escape(filename, quote=True)}">Download photo</a>
<p>On iPhone, you can also press and hold the image to save it to Photos.</p></html>'''
            response_bytes = web_page.encode("utf-8")
            content_type = "text/html; charset=utf-8"
        else:
            try:
                response_bytes = shared_photo["data"] if shared_photo["data"] is not None else shared_photo["path"].read_bytes()
            except OSError:
                self.send_error(404, "Photo unavailable")
                return
            content_type = mimetypes.guess_type(filename)[0] or "image/jpeg"
        self.send_response(200)
        # sends the requested image or web page back to the phone
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(response_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.path.endswith("/download"):
            from urllib.parse import quote
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(filename, safe=""))
        self.end_headers()
        try:
            self.wfile.write(response_bytes)
        except (BrokenPipeError, ConnectionResetError):
            pass


# starts a small local web server if it is not already running
def start_share_server():
    global share_server
    if share_server is None:
        share_server = ThreadingHTTPServer(("0.0.0.0", SHARE_PORT), PhotoShareHandler)
        share_server.daemon_threads = True
        threading.Thread(target=share_server.serve_forever, daemon=True).start()


# makes the current photo sharing link stop working
def end_share():
    global active_share
    with share_lock:
        active_share = None


# ends photo sharing and closes the local web server
def stop_share_server():
    global share_server
    end_share()
    if share_server is not None:
        share_server.shutdown()
        share_server.server_close()
        share_server = None


# finds the gallery item for the photo strip currently on the results screen
def get_result_item():
    # finds the exact gallery item for the strip that was just saved
    for item in load_gallery_items():
        if finished_strip_path in item.share_files:
            return item
    if finished_strip_path is not None:
        return GalleryItem(0, [finished_strip_path], "legacy_strip", [finished_strip_path], [finished_strip_path], None)
    return None


# creates a temporary download link and displays its QR code
def share_photo(item):
    global popup, popup_message, qr_image, active_share
    end_share()
    try:
        import qrcode
        if item is None or not item.share_files:
            raise OSError("No saved photo to share")
        photo_paths = [check_photo_path(photo_path) for photo_path in item.share_files]
        path = photo_paths[0]
        photo_bytes = None
        filename = path.name
        if len(photo_paths) > 1:
            # makes a temporary strip in memory if an old session only has individual photos
            if len(photo_paths) != 4:
                raise OSError("No single saved strip found")
            images = [cv2.imread(str(photo_path)) for photo_path in photo_paths]
            if any(photo is None for photo in images):
                raise OSError("Photo unavailable")
            photo_height, photo_width = images[0].shape[:2]
            gap = max(4, round(photo_width * .025))
            border = max(6, round(photo_width * .035))
            strip_image = np.full((2 * border + 4 * photo_height + 3 * gap, photo_width + 2 * border, 3), 255, dtype=np.uint8)
            for photo_number, photo in enumerate(images):
                y = border + photo_number * (photo_height + gap)
                strip_image[y:y+photo_height, border:border+photo_width] = cv2.resize(photo, (photo_width, photo_height))
            success, jpeg_image = cv2.imencode(".jpg", strip_image, [cv2.IMWRITE_JPEG_QUALITY, STRIP_JPEG_QUALITY])
            if not success:
                raise OSError("Could not make download")
            photo_bytes = jpeg_image.tobytes()
            filename = "remibooth_strip.jpg"
        elif not path.is_file():
            raise OSError("Photo unavailable")
        wifi_address = get_wifi_address()
        start_share_server()
        # creates a random link that expires after ten minutes
        token = secrets.token_urlsafe(18)
        url = f"http://{wifi_address}:{SHARE_PORT}/s/{token}"
        qr_code = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
        qr_code.add_data(url)
        qr_code.make(fit=True)
        qr_squares = qr_code.get_matrix()  # gets the black and white squares used to draw the QR code
        qr_size = len(qr_squares)
        square_size = 156 // qr_size
        if square_size < 2:
            raise ValueError("QR too large for screen")
        qr_image = pygame.Surface((qr_size * square_size, qr_size * square_size))
        qr_image.fill(WHITE)
        # draws each black square of the QR code on the small screen
        for y, row in enumerate(qr_squares):
            for x, is_black in enumerate(row):
                if is_black:
                    pygame.draw.rect(qr_image, (0, 0, 0), (x * square_size, y * square_size, square_size, square_size))
        with share_lock:
            active_share = {"token": token, "expires": time.monotonic() + SHARE_TIME_SECONDS,
                           "path": path, "name": filename, "data": photo_bytes}
        popup = "share"
        print("QR sharing on", wifi_address, "port", SHARE_PORT)
    except ImportError:
        show_message("Install qrcode", "sudo apt install python3-qrcode")
    except (OSError, ValueError, cv2.error) as error:
        print("Sharing error:", error)
        show_message("Could not start sharing", "Check Wi-Fi and port 8765")


# opens a popup with a main message and extra information
def show_message(title, detail):
    global popup, popup_message
    popup_message = (title, detail)
    popup = "message"


# opens a confirmation popup before deleting a photo or session
def ask_to_delete(item, from_screen):
    global popup, popup_item, popup_from
    if item is not None:
        popup_item = item
        popup_from = from_screen
        popup = "delete"


# deletes the selected saved files only after checking their locations
def delete_gallery_item(item):
    # checks all files before deleting anything; keeps old individual photos if their session was only guessed
    files_to_delete = list(dict.fromkeys(check_photo_path(photo_path) for photo_path in item.delete_files))
    session_file = item.session_file
    # checks the session record is safe to delete too
    if session_file is not None:
        session_file = Path(session_file)
        if (session_file.is_symlink() or session_file.resolve().parent != SESSION_FOLDER.resolve()
                or session_file.suffix != ".json"):
            raise OSError("Invalid session record")
    end_share()
    for path in files_to_delete:
        path.unlink(missing_ok=True)
    if session_file is not None:
        session_file.unlink(missing_ok=True)


# deletes the selected item and refreshes the gallery or results screen
def confirm_delete():
    global gallery_items, gallery_page
    item, from_screen = popup_item, popup_from
    try:
        delete_gallery_item(item)
    except OSError as error:
        print("Delete error:", error)
        if from_screen == "results" and finished_strip_path is not None and not finished_strip_path.exists():
            close_results()
        gallery_image_cache.clear()
        if gallery_open:
            gallery_items = load_gallery_items()
            change_gallery_page(0)
        show_message("Could not delete everything", "Check the gallery and file permissions")
        return
    # closes the confirmation popup and refreshes the gallery
    close_popup()
    gallery_image_cache.clear()
    if from_screen == "results":
        close_results()
    else:
        gallery_items = load_gallery_items()
        change_gallery_page(0)


# closes the popup and disables any active QR sharing link
def close_popup():
    global popup, popup_item, popup_from, qr_image
    end_share()
    popup = None
    popup_item = None
    popup_from = None
    qr_image = None


# handles menu, cancel, delete and shutdown button presses
def handle_popup_click(x, y):
    global running, shutdown_requested
    global photo_mode, session_photos, popup
    if popup == "menu":
        if touch_inside_button(menu_back_button, x, y, 7, 4):
            close_popup()
        elif menu_mode_button.collidepoint(x, y):
            photo_mode = "Single" if photo_mode == "Photobooth" else "Photobooth"
            session_photos = []
        elif menu_shutdown_button.collidepoint(x, y):
            popup = "power"
    elif touch_inside_button(popup_back_button, x, y, 9, 7):
        if popup == "power":
            popup = "menu"
        else:
            close_popup()
    elif popup == "delete" and touch_inside_button(popup_confirm_button, x, y, 6, 7):
        confirm_delete()
    elif popup == "power" and touch_inside_button(popup_confirm_button, x, y, 6, 7):
        # requests a safe shutdown after the camera, touchscreen and display have been closed
        shutdown_requested = True
        screen.fill(RESULT_BACKGROUND_COLOUR)
        draw_text("Shutting down...", 160, 110)
        # keeps the shutdown message visible without battery or storage icons
        update_display()
        running = False


# draws the current menu, QR code, confirmation or message popup
def draw_popup():
    screen.fill(RESULT_BACKGROUND_COLOUR)
    if popup == "share":
        with share_lock:
            expiry_time = active_share["expires"] if active_share else 0
        if time.monotonic() >= expiry_time:
            end_share()
            show_message("Share link expired", "Tap Back and Share again")
        else:
            draw_text("Scan to download", 160, 15)
            screen.blit(qr_image, qr_image.get_rect(center=(160, 104)))
            draw_text("Phone and camera: same Wi-Fi", 160, 187, small_font)
            draw_button("Back", popup_back_button)
            seconds_left = max(0, math.ceil(expiry_time - time.monotonic()))
            draw_text(f"{seconds_left // 60}:{seconds_left % 60:02d} left", 241, 218, small_font)
            return
    if popup == "menu":
        draw_menu()
    elif popup == "delete":
        draw_text("Delete this session?" if len(popup_item.photo_paths) == 4 or popup_item.item_type in ("legacy_strip", "legacy_session") or isinstance(popup_item.item_type, tuple) else "Delete this photo?", 160, 76)
        photo_count = len(set(popup_item.delete_files))
        draw_text(f"Permanently remove {photo_count} saved image" + ("s" if photo_count != 1 else ""), 160, 111, small_font)
        draw_text("This cannot be undone.", 160, 135, small_font)
        if popup_item.item_type == "legacy_session":
            draw_text("Older individual copies will be kept.", 160, 157, small_font)
        draw_button("Cancel", popup_back_button)
        draw_button("Delete", popup_confirm_button, (153, 48, 48))
    elif popup == "power":
        draw_text("Turn off Remibooth?", 160, 76)
        draw_text("Safely shut down the camera", 160, 111, small_font)
        draw_text("Photos already saved will remain.", 160, 137, small_font)
        draw_button("Cancel", popup_back_button)
        draw_button("Shut down", popup_confirm_button, (153, 48, 48))
    elif popup == "message":
        draw_text(popup_message[0], 160, 94, small_font)
        draw_text(popup_message[1], 160, 119, small_font)
        draw_button("Back", popup_back_button)

# ========== PHYSICAL SHUTTER BUTTON (GPIO5, pin 29 to GND pin 30) ==========
# uses a pull-up so a released button reads HIGH; if lgpio is missing, the touchscreen still works
shutter_gpio = None
shutter_was_pressed = False
last_shutter_press = 0.0
try:
    import lgpio
    shutter_gpio = lgpio.gpiochip_open(0)
    lgpio.gpio_claim_input(shutter_gpio, 5, lgpio.SET_PULL_UP)
    print("Physical shutter ready on GPIO5", flush=True)
except Exception as error:
    print(f"Physical shutter disabled: {error}. Install python3-lgpio if needed.", flush=True)
    if shutter_gpio is not None:
        try:
            lgpio.gpiochip_close(shutter_gpio)
        except Exception:
            pass
    shutter_gpio = None

# checks the GPIO button and starts a session when it is pressed
def check_shutter_button():
    global shutter_was_pressed, last_shutter_press
    if shutter_gpio is None:
        return
    try:
        button_down = (lgpio.gpio_read(shutter_gpio, 5) == 0)
    except Exception as error:
        print(f"Physical shutter read failed: {error}", flush=True)
        return
    # takes a photo session once per new press, even if the button is held down
    current_time = time.monotonic()
    if (button_down and not shutter_was_pressed and current_time - last_shutter_press >= 0.25
            and popup is None and not gallery_open
            and finished_strip is None and countdown_started is None):
        start_session()
        last_shutter_press = current_time
    shutter_was_pressed = button_down

# ========== OPTIONAL REMOTE SCREEN CLICKS ==========
# only accepts remote clicks locally through the existing SSH tunnel
remote_click_connection = None
try:
    remote_click_connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    remote_click_connection.bind(("127.0.0.1", 8766))
    remote_click_connection.setblocking(False)
    print("Virtual mouse input ready on localhost:8766", flush=True)
except OSError as error:
    print(f"Virtual mouse input disabled: {error}", flush=True)
    if remote_click_connection is not None:
        remote_click_connection.close()
    remote_click_connection = None

# turns local remote clicks into touchscreen-style events
def check_remote_clicks():
    if remote_click_connection is None:
        return
    # checks for a maximum of eight clicks at a time so the preview stays smooth
    for _ in range(8):
        try:
            click_data, sender_address = remote_click_connection.recvfrom(64)
        except BlockingIOError:
            return
        except OSError:
            return
        try:
            x_text, y_text = click_data.decode("ascii").split(",", 1)
            x, y = int(x_text), int(y_text)
        except (ValueError, UnicodeError):
            continue
        if 0 <= x < SCREEN_WIDTH and 0 <= y < SCREEN_HEIGHT:
            pygame.event.post(pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, {"pos": (x, y), "button": 1}
            ))

# ========== THE MAIN CAMERA LOOP ==========

running = True
shutdown_requested = False

try:
    # repeats while the camera is running and checks all input and battery information
    while running:
        check_touchscreen()
        check_remote_clicks()
        check_battery()
        check_charger()
        check_shutter_button()

        # handles clicks and keyboard presses depending on which screen is open
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            # handles touchscreen or remote mouse clicks
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x, y = event.pos

                if popup is not None:
                    handle_popup_click(x, y)
                    break
                if gallery_open:
                    if gallery_items and touch_inside_button(gallery_share_button, x, y, 3, 7):
                        share_photo(gallery_items[gallery_page])
                        break
                    elif gallery_items and touch_inside_button(gallery_delete_button, x, y, 2, 7):
                        ask_to_delete(gallery_items[gallery_page], "gallery")
                        break
                    elif touch_inside_button(gallery_back, x, y, 10, 8):
                        close_gallery()
                        break
                    elif touch_inside_button(previous_button, x, y, 13, 5):
                        change_gallery_page(-1)
                    elif touch_inside_button(next_button, x, y, 13, 5):
                        change_gallery_page(1)
                elif finished_strip is not None:
                    if touch_inside_button(result_share_button, x, y, 1, 5):
                        share_photo(get_result_item())
                        break
                    elif touch_inside_button(result_delete_button, x, y, 1, 5):
                        ask_to_delete(get_result_item(), "results")
                        break
                    elif touch_inside_button(back_button, x, y, 3, 5):
                        close_results()
                        break

                elif countdown_started is None:
                    if menu_touch_area.collidepoint(x, y):
                        popup = "menu"
                        break
                    elif touch_inside_button(gallery_button, x, y, 4, 3):
                        open_gallery()
                        break
                    elif touch_inside_button(left_arrow, x, y, 12, 17):
                        filter_index = (filter_index - 1) % len(filter_names)
                    elif touch_inside_button(right_arrow, x, y, 12, 17):
                        filter_index = (filter_index + 1) % len(filter_names)
                    elif math.hypot(x - shutter_center[0], y - shutter_center[1]) <= SHUTTER_RADIUS + 10:
                        start_session()

            # handles keyboard shortcuts for testing and remote use
            elif event.type == pygame.KEYDOWN:
                if popup is not None:
                    if event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                        close_popup()
                    break
                if gallery_open:
                    if event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                        close_gallery()
                        break
                    elif event.key in (pygame.K_a, pygame.K_LEFT):
                        change_gallery_page(-1)
                    elif event.key in (pygame.K_d, pygame.K_RIGHT):
                        change_gallery_page(1)

                elif finished_strip is not None:
                    if event.key in (pygame.K_BACKSPACE, pygame.K_ESCAPE, pygame.K_SPACE):
                        close_results()
                        break

                elif event.key == pygame.K_ESCAPE:
                    running = False
                    break

                elif countdown_started is None:
                    if event.key in (pygame.K_a, pygame.K_LEFT):
                        filter_index = (filter_index - 1) % len(filter_names)
                    elif event.key in (pygame.K_d, pygame.K_RIGHT):
                        filter_index = (filter_index + 1) % len(filter_names)
                    elif event.key == pygame.K_SPACE:
                        start_session()
                    elif event.key == pygame.K_g:
                        show_grid = not show_grid
                    elif event.key == pygame.K_m:
                        mirror_photo = not mirror_photo
                    elif event.key == pygame.K_p:
                        photo_mode = "Single" if photo_mode == "Photobooth" else "Photobooth"
                        session_photos = []
                    elif event.key == pygame.K_v:
                        open_gallery()
                        break

        if not running:
            break

        # displays popups before any other screen
        if popup is not None:
            draw_popup()
            update_display()
            continue

        # draws the gallery or results separately from the camera preview
        if gallery_open:
            draw_gallery()
            update_display()
            continue

        if finished_strip is not None:
            draw_results()
            update_display()
            continue

        # ========== APPLYS THE SELECTED FILTER ==========
        # only reads the camera when the live preview is needed
        camera_frame = camera.capture_array("main")
        if mirror_photo:
            camera_frame = cv2.flip(camera_frame, 1)
        filter_name = filter_names[filter_index]
        # uses small images for the filtered preview and avoids resizing if the size is already correct
        if camera_frame.shape[1::-1] == PREVIEW_SIZE:
            small_preview = camera_frame
        else:
            small_preview = cv2.resize(camera_frame, PREVIEW_SIZE,
                                       interpolation=cv2.INTER_AREA)
        filtered_preview = FILTERS[filter_name](small_preview)
        current_time_ms = pygame.time.get_ticks()

        # ========== AUTOMATICALLY PHOTO CAPTURES ==========
        if countdown_started is not None:
            # takes a photo once the countdown reaches the selected number of seconds
            countdown_elapsed = (current_time_ms - countdown_started) / 1000
            if countdown_elapsed >= COUNTDOWN_SECONDS:
                # briefly pauses the preview to take a high quality photo with the same filter and mirror settings
                try:
                    # keeps the last preview visible while the camera changes settings
                    pygame.draw.rect(screen, (28, 28, 28), (91, 98, 138, 30), border_radius=5)
                    draw_text("Taking photo...", 160, 113, small_font)
                    update_display()
                    full_photo = camera.switch_mode_and_capture_array(
                        photo_settings, "main"
                    )
                    if mirror_photo:
                        full_photo = cv2.flip(full_photo, 1)
                    photo = FILTERS[filter_name](full_photo)
                    del full_photo
                    print(f"Captured high-res photo: {photo.shape[1]}x{photo.shape[0]}")
                    # keeps photos in memory until the full strip is saved
                    if photos_needed == 1:
                        single_photo_path = save_photo(photo)
                    session_photos.append(photo)
                    flash_started = pygame.time.get_ticks()
                    print(f"Photo {len(session_photos)} of {photos_needed}")
                    # starts another countdown or saves the finished photo session
                    if len(session_photos) < photos_needed:
                        countdown_started = pygame.time.get_ticks()
                    else:
                        countdown_started = None
                        if photos_needed == 4:
                            finished_strip, finished_strip_path = save_photo_strip(session_photos)
                        else:
                            save_session_details([single_photo_path])
                            photo_saved_time = pygame.time.get_ticks()
                except (OSError, ValueError, RuntimeError, MemoryError, cv2.error) as error:
                    print("High-resolution capture error:", error)
                    countdown_started = None
                    flash_started = None
                    photo_saved_time = None

        # shows the four photos as soon as the strip is saved
        if finished_strip is not None:
            flash_started = None
            draw_results()
            update_display()
            continue

        # ========== DRAWS THE LIVE CAMERA SCREEN ==========
        screen.fill(BACKGROUND_COLOUR)
        draw_image(filtered_preview, preview_area)
        if show_grid:
            draw_grid()

        if countdown_started is None:
            draw_arrow(19, 92, "left")
            draw_arrow(301, 92, "right")
            draw_text(filter_name, 160, 164)
            draw_gallery_button()
        else:
            # shows progress dots and countdown while taking photos
            draw_photo_progress()
            countdown_elapsed = (pygame.time.get_ticks() - countdown_started) / 1000
            seconds_left = max(1, math.ceil(COUNTDOWN_SECONDS - countdown_elapsed))
            draw_text(str(seconds_left), 160, 92, countdown_font)
            draw_text(f"Photo {len(session_photos) + 1} / {photos_needed}",
                      160, 26, small_font)

        # draws the shutter button; the photo mode is changed in the menu
        draw_shutter()

        if photo_saved_time is not None:
            if current_time_ms - photo_saved_time < 1200:
                draw_text("Photo saved!", 160, 92)
            else:
                photo_saved_time = None

        # makes a white flash on the screen without changing the saved photo
        if flash_started is not None:
            if pygame.time.get_ticks() - flash_started < FLASH_TIME_MS:
                pygame.draw.rect(screen, WHITE, preview_area)
            else:
                flash_started = None

        update_display()
        # optionally logs the actual preview speed every ten seconds
        if SHOW_SPEED_LOG:
            preview_count += 1
            current_time_seconds = time.monotonic()
            if current_time_seconds - speed_log_start >= 10:
                print(f"Remibooth live preview: {preview_count / (current_time_seconds - speed_log_start):.1f} FPS "
                      f"({filter_name}, {PREVIEW_SIZE[0]}x{PREVIEW_SIZE[1]})",
                      flush=True)
                preview_count = 0
                speed_log_start = current_time_seconds

finally:
    # closes hardware and the sharing server even if the program stops with an error
    if shutter_gpio is not None:
        try:
            lgpio.gpiochip_close(shutter_gpio)
        except Exception:
            pass
    stop_share_server()
    if touchscreen is not None:
        touchscreen.close()
    screen_file.close()
    camera.stop()
    camera.close()
    if battery_connection is not None:
        battery_connection.close()
    pygame.quit()

# turns off the Pi safely after closing the camera and other resources
if shutdown_requested:
    subprocess.run(["/usr/bin/systemctl", "--no-block", "poweroff"], check=True)
