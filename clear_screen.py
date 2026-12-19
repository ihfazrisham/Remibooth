from pathlib import Path

# sets the screen size and uses 2 bytes for each pixel (16 bit colour)
screen_width = 320
screen_height = 240
bytes_per_pixel = 2

# creates a black image by setting every pixel to zero
black_screen = bytes(screen_width * screen_height * bytes_per_pixel)

# clears the screen by sending the black image to the display
screen_file = Path("/dev/fb0")
screen_file.write_bytes(black_screen)
